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
    """Solve one configuration per worker over the published data matrices, and return what each reported.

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
        same lists whichever worker happens to finish first.  A worker whose solve raises
        reports a `WorkerFailure`; one that dies without reporting anything (a hard kill)
        appears in neither list. Either way the barrier of its exchange partition is broken,
        so the other workers of that partition finish their budget without exchanging.

    Raises:
        ValueError: If the coordinator count does not match the worker count.
    """
    if len(coordinators) != len(configs):
        raise ValueError(f"Expected one coordinator per worker: got {len(coordinators)} for {len(configs)} workers.")
    requirements = progress_reporter.snapshot_requirements if (progress_reporter is not None) else None
    view = ParallelProgressView(progress_reporter, len(configs)) if (requirements is not None) else None  # ty: ignore[invalid-argument-type]  # requirements imply a reporter
    reports = _WorkerReports([coordinator.snapshot_exchanger for coordinator in coordinators], view)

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
        _drain(messages, workers, reports)
        if view is not None:
            view.finish()
    finally:
        _shut_down(workers)
    return (
        sorted(reports.collected, key=lambda result: result.worker_index),
        sorted(reports.failures, key=lambda failure: failure.worker_index),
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


def _drain(messages: Queue, workers: Sequence[BaseProcess], reports: "_WorkerReports") -> None:
    """Handle messages until every worker has reported (a result or a failure) or none is left alive."""
    while not reports.has_every_worker_reported(len(workers)):
        try:
            reports.handle(messages.get(timeout=_POLL_SECONDS))
        except queue_module.Empty:
            reports.notice_dead_workers(workers)
            if not any(worker.is_alive() for worker in workers):
                # one last look: a worker can exit with messages still in flight through the queue
                _drain_remaining(messages, reports)
                break


def _drain_remaining(messages: Queue, reports: "_WorkerReports") -> None:
    """Handle whatever reports are still in flight, giving each a short wait before giving up.

    Every worker is dead by the time this runs, so the queue can only shrink; the loop ends at
    the first empty poll.
    """
    while True:
        try:
            reports.handle(messages.get(timeout=_POLL_SECONDS))
        except queue_module.Empty:
            break


def _shut_down(workers: Sequence[BaseProcess]) -> None:
    """Wait for each worker to exit, killing any that will not."""
    for worker in workers:
        worker.join(timeout=_JOIN_SECONDS)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=_JOIN_SECONDS)


# ==================================================================================================
#  _WorkerReports
# ==================================================================================================
class _WorkerReports:
    """The worker reports collect what the workers sent, and react to each worker that is lost.

    A worker is lost when it reports a failure, or when it stops without reporting. The parent
    then tells the progress view, and breaks the barrier of the lost worker's exchange partition,
    so the other workers of that partition finish their budget without exchanging and none waits
    for the lost worker.
    """

    def __init__(self, snapshot_exchangers: Sequence[SnapshotExchanger], view: ParallelProgressView | None) -> None:
        """Start with no reports.

        Args:
            snapshot_exchangers: each worker's exchanger, in worker order.
            view: the live progress view, or `None` when nothing renders.
        """
        self.collected: list[WorkerResult] = []
        self.failures: list[WorkerFailure] = []
        self.lost_workers: set[int] = set()
        self._snapshot_exchangers = snapshot_exchangers
        self._view = view

    def has_every_worker_reported(self, n_workers: int) -> bool:
        """Return whether every worker has reported a result or a failure."""
        return len(self.collected) + len(self.failures) >= n_workers

    def handle(self, message: "ProgressSnapshot | WorkerResult | WorkerFailure") -> None:
        """Fold one message into the results (a result), the failures, or the rendered view (a snapshot)."""
        if isinstance(message, WorkerResult):
            self.collected.append(message)
            if self._view is not None:
                self._view.on_worker_finished(message)
        elif isinstance(message, WorkerFailure):
            self.failures.append(message)
            self._mark_lost(message.worker_index)
        elif self._view is not None:
            self._view.on_snapshot(message)

    def notice_dead_workers(self, workers: Sequence[BaseProcess]) -> None:
        """Mark lost each worker that stopped without reporting a result."""
        indices_with_result = {result.worker_index for result in self.collected}
        for index, worker in enumerate(workers):
            if (not worker.is_alive()) and (index not in indices_with_result):
                self._mark_lost(index)

    def _mark_lost(self, worker_index: int) -> None:
        """Tell the view about a lost worker and break its partition's barrier, once per worker."""
        if worker_index in self.lost_workers:
            return
        self.lost_workers.add(worker_index)
        self._snapshot_exchangers[worker_index].break_barrier()
        if self._view is not None:
            self._view.on_worker_died(worker_index)
