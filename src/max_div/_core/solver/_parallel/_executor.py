"""One solver runs per worker process over shared data matrices, and the executor collects the results.

Workers are **spawned, never forked**.  The parent runs numba parallel code while computing the
data matrices, and numba's threading layer does not survive a fork — a forked child deadlocks on
its first parallel call.

Each worker is a process rather than a thread because the search is Python-level and would contend
on the interpreter lock.  Only the data matrices are shared; every worker allocates its own
bookkeeping, which is small next to the data matrices.

One queue carries everything the workers send — progress snapshots while they solve, a result each
when they finish — and the parent drains it in a render loop that runs *while* the workers solve.
Workers never write to their own stdout; the parent owns the only terminal writer.  The queue is
deliberately unbounded (see `_progress_channel` for why a bounded one deadlocks on a dying worker).
"""

import multiprocessing
import queue as queue_module
import time
import traceback
from collections.abc import Sequence
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue

from max_div._core.distance_storage import PublishedDataMatrixRecords, SharedMemoryDataMatrixReader
from max_div._core.solver._progress_reporting import ProgressReporter, ProgressSnapshot, SnapshotRequirements
from max_div._core.solver._solver_config import SolverConfig

from ._coordinator import WorkerCoordinator
from ._progress_channel import ForwardingProgressReporter
from ._progress_view import ParallelProgressView
from ._result import WorkerFailure, WorkerResult
from ._snapshot_exchanger import SnapshotExchanger

# The drain loop wakes this often to re-check liveness while the queue is empty.  Messages that
# arrive are handled at once; this only bounds the wait after the last worker dies before that is
# noticed — short enough to notice fast, long enough that the poll costs nothing.  Not tied to
# solver runtime.
_POLL_SECONDS = 0.2

# Grace for a worker to exit on its own after reporting — normally immediate, since it just closes
# its shared-memory view and returns.  This only bounds the wait before force-terminating one that
# hangs in teardown; generous because it is off the critical path, and unrelated to solver runtime.
_JOIN_SECONDS = 30.0


def run_workers(
    configs: list[SolverConfig],
    published_matrix_records: PublishedDataMatrixRecords,
    coordinators: Sequence[WorkerCoordinator],
    progress_reporter: ProgressReporter | None = None,
) -> tuple[list[WorkerResult], list[WorkerFailure]]:
    """Solve one configuration per worker over the published data matrices, and return each result or failure.

    Deciding what a failure means — warn, raise — is the caller's policy; `WorkerResult.best`
    raises when no result came back at all.

    Args:
        configs: one solver configuration per worker, in worker order.
        published_matrix_records: the records of the data matrices that this process published in
            shared memory; every worker builds its distance stores over them.
        coordinators: one coordinator per worker, in worker order; `_coordinator` documents
            what a coordinator carries between the workers.
        progress_reporter: renders the workers' combined progress from this (parent) process; a
            reporter that renders nothing — or `None` — turns all forwarding off.

    Returns:
        `(results, failures)`, each in worker order, not arrival order, so the caller sees the
        same lists whichever worker happens to finish first.

        Each worker is in 1 of the 2 lists.  A worker without a result gets a `WorkerFailure` in 1 of 2 ways:

        - If its solve raises, the worker reports the `WorkerFailure` itself.
        - If its process stops without reporting anything, such as when the OS kills it, this function
          adds a `WorkerFailure` with the exit code of the process.

        After either kind of failure, the workers that could exchange solutions with the failed worker
        finish their budget without exchanging.

    Raises:
        ValueError: If the coordinator count does not match the worker count.
    """
    if len(coordinators) != len(configs):
        raise ValueError(f"Expected one coordinator per worker: got {len(coordinators)} for {len(configs)} workers.")
    requirements = progress_reporter.snapshot_requirements if (progress_reporter is not None) else None
    view = ParallelProgressView(progress_reporter, len(configs)) if (requirements is not None) else None  # ty: ignore[invalid-argument-type]  # requirements imply a reporter
    report_handler = _WorkerReportHandler([coordinator.snapshot_exchanger for coordinator in coordinators], view)

    context = multiprocessing.get_context("spawn")
    messages: Queue = context.Queue()
    workers = [
        context.Process(
            target=solve_in_worker,
            args=(index, config, published_matrix_records, coordinators[index], messages, requirements),
            daemon=True,
        )
        for index, config in enumerate(configs)
    ]
    if view is not None:
        view.start()
    for worker in workers:
        worker.start()
    try:
        report_handler.drain(messages, workers)
        if view is not None:
            view.finish()
    finally:
        _shut_down(workers)
    return (
        sorted(report_handler.results, key=lambda result: result.worker_index),
        sorted(report_handler.failures, key=lambda failure: failure.worker_index),
    )


def solve_in_worker(
    worker_index: int,
    config: SolverConfig,
    published_matrix_records: PublishedDataMatrixRecords,
    coordinator: WorkerCoordinator,
    messages: Queue,
    requirements: SnapshotRequirements | None,
) -> None:
    """Solve one configuration in this process and report the result, then release the shared data matrices.

    This function is the entry point of a spawned worker, so it must stay importable by name — a
    spawned child reconstructs the function from its module path rather than inheriting it.
    """
    if requirements is not None:
        reporter: ProgressReporter = ForwardingProgressReporter(messages, worker_index, requirements)
    else:
        reporter = ProgressReporter.silent()
    try:
        with SharedMemoryDataMatrixReader(published_matrix_records) as data_matrix_reader:
            # each distance spec of the config's objectives names a matrix id, and `published_matrix_records`
            # gives the shared-memory segment of each matrix id
            solver = config.build_solver(data_matrix_reader=data_matrix_reader)
            t_start = time.monotonic()
            solution = solver.solve(coordinator=coordinator, progress_reporter=reporter)
            messages.put(
                WorkerResult(
                    worker_index=worker_index,
                    seed=config.seed,
                    t_start=t_start,
                    solution=solution,
                    worker_group_changes=coordinator.worker_group_changes,
                )
            )
    except Exception as exc:  # noqa: BLE001 -- report ANY failure to the parent
        # the exception is suppressed after reporting: re-raising would print the traceback to
        # this worker's own stderr, interleaving with the parent's live progress view
        messages.put(WorkerFailure(worker_index=worker_index, error=repr(exc), traceback_text=traceback.format_exc()))


def _shut_down(workers: Sequence[BaseProcess]) -> None:
    """Wait for each worker to exit, killing any that will not."""
    for worker in workers:
        worker.join(timeout=_JOIN_SECONDS)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=_JOIN_SECONDS)


# ==================================================================================================
#  _WorkerReportHandler
# ==================================================================================================
class _WorkerReportHandler:
    """A worker report handler collects what the workers sent, and reacts to each worker that is lost.

    A worker is lost when it reports a failure, or when it stops without reporting. The parent
    then tells the progress view, and breaks the barrier of the lost worker's exchange partition,
    so the other workers of that partition finish their budget without exchanging and none waits
    for the lost worker.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self, snapshot_exchanger_per_worker: Sequence[SnapshotExchanger], view: ParallelProgressView | None
    ) -> None:
        """Start with no reports.

        Args:
            snapshot_exchanger_per_worker: each worker's exchanger, in worker order; the workers of 1
                partition hold the same exchanger.
            view: the live progress view, or `None` when nothing renders.
        """
        self.results: list[WorkerResult] = []
        self.failures: list[WorkerFailure] = []
        self.lost_worker_indices: set[int] = set()
        self._snapshot_exchanger_per_worker = snapshot_exchanger_per_worker
        self._view = view

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def drain(self, messages: Queue, workers: Sequence[BaseProcess]) -> None:
        """Handle messages until every worker has reported (a result or a failure) or none is left alive.

        When no message arrives within the poll interval, mark each worker that stopped without a result as
        lost. After the last message, add a failure for each worker that stopped without reporting.
        """
        while len(self.results) + len(self.failures) < len(workers):
            try:
                self.handle(messages.get(timeout=_POLL_SECONDS))
            except queue_module.Empty:
                self.notice_dead_workers(workers)
                if not any(worker.is_alive() for worker in workers):
                    # one last look: a worker can exit with messages still in flight through the queue
                    self._drain_remaining(messages)
                    break
        self._add_failures_of_workers_without_report(workers)

    def handle(self, message: "ProgressSnapshot | WorkerResult | WorkerFailure") -> None:
        """Record one message: a result in `results`, a failure in `failures`, a progress snapshot in the view.

        A failure also marks its worker lost.
        """
        if isinstance(message, WorkerResult):
            self.results.append(message)
            if self._view is not None:
                self._view.on_worker_finished(message)
        elif isinstance(message, WorkerFailure):
            self.failures.append(message)
            self._mark_lost_and_break_barrier(message.worker_index)
        elif self._view is not None:
            self._view.on_snapshot(message)

    def notice_dead_workers(self, workers: Sequence[BaseProcess]) -> None:
        """Mark as lost each worker that stopped without reporting a result."""
        indices_with_result = {result.worker_index for result in self.results}
        for index, worker in enumerate(workers):
            if (not worker.is_alive()) and (index not in indices_with_result):
                self._mark_lost_and_break_barrier(index)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _drain_remaining(self, messages: Queue) -> None:
        """Handle whatever reports are still in flight, giving each a short wait before giving up.

        Every worker is dead by the time this runs, so the queue can only shrink; the loop ends at
        the first empty poll.
        """
        while True:
            try:
                self.handle(messages.get(timeout=_POLL_SECONDS))
            except queue_module.Empty:
                break

    def _add_failures_of_workers_without_report(self, workers: Sequence[BaseProcess]) -> None:
        """For each worker that reported nothing, add a failure with the exit code of the worker's process.

        Call this method only after the last message has been handled: a worker can stop while its
        result is still in the queue.
        """
        indices_with_report = {report.worker_index for report in (*self.results, *self.failures)}
        for index, worker in enumerate(workers):
            if index not in indices_with_report:
                self.handle(WorkerFailure.from_exit_code(worker_index=index, exit_code=worker.exitcode))

    def _mark_lost_and_break_barrier(self, worker_index: int) -> None:
        """Tell the view about a lost worker and break its partition's barrier, once per worker."""
        if worker_index in self.lost_worker_indices:
            return
        self.lost_worker_indices.add(worker_index)
        self._snapshot_exchanger_per_worker[worker_index].break_barrier()
        if self._view is not None:
            self._view.on_worker_died(worker_index)
