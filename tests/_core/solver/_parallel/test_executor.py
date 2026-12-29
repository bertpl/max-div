import os
import queue
import signal
from dataclasses import dataclass

import numpy as np
import pytest

from max_div._core.distance_storage import SharedMemoryDataMatrixPublisher
from max_div._core.problem import MaxDivProblem
from max_div._core.solver._builders import MaxDivSolverBuilder
from max_div._core.solver._duration import iterations
from max_div._core.solver._parallel import (
    ExchangeIntervalRule,
    WorkerCoordinator,
    WorkerGrouping,
    WorkerResult,
    run_workers,
)
from max_div._core.solver._parallel._executor import _WorkerReportHandler, solve_in_worker
from max_div._core.solver._parallel._progress_view import ParallelProgressView
from max_div._core.solver._parallel._result import WorkerFailure
from max_div._core.solver._presets import SolverPreset
from max_div._core.solver._progress_reporting import ProgressReporter, SnapshotRequirements, Verbosity


def _coordinators(config, group_sizes: list[int]) -> list[WorkerCoordinator]:
    """Return 1 coordinator per worker of a fixed grouping with the given group sizes."""
    return WorkerCoordinator.for_each_worker(
        WorkerGrouping.fixed(group_sizes),
        ExchangeIntervalRule.for_budget(iterations(50)),
        k=config.k,
        score_length=config.score_length,
    )


_SEEDS = (11, 22, 33)


def _builder() -> MaxDivSolverBuilder:
    """Return a builder over a problem small enough to solve several times in a test."""
    rng = np.random.default_rng(20260809)
    problem = MaxDivProblem.new(rng.random((60, 3)).astype(np.float32), k=6)
    return MaxDivSolverBuilder(problem).with_preset(iterations(50), SolverPreset.SMART)


@pytest.fixture
def parallel_results():
    """Run one set of spawned workers, and hand back their results with the builder used."""
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        results, failures = run_workers(
            [config.with_seed(seed) for seed in _SEEDS],
            published_matrix_records,
            _coordinators(config, [1] * len(_SEEDS)),
        )
        assert failures == []
        yield (builder, results)


def test_every_worker_reports_a_result(parallel_results):
    """A parallel solve returns one result per configuration, each carrying a full selection."""
    # --- arrange / act ----------------
    builder, results = parallel_results

    # --- assert -----------------------
    assert len(results) == len(_SEEDS)
    assert all(result.i_selected.size == builder._k for result in results)


def test_results_come_back_in_worker_order(parallel_results):
    """Results are ordered by worker rather than by who finished first."""
    # --- arrange / act ----------------
    _, results = parallel_results

    # --- assert -----------------------
    assert [result.worker_index for result in results] == list(range(len(_SEEDS)))
    assert [result.seed for result in results] == list(_SEEDS)


def test_a_worker_reproduces_the_same_solve_run_alone(parallel_results):
    """A worker's selection is what the same configuration and seed produce in a single process."""
    # --- arrange ----------------------
    builder, results = parallel_results

    # --- act --------------------------
    alone = builder.with_seed(_SEEDS[0]).build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    np.testing.assert_array_equal(np.sort(results[0].i_selected), np.sort(alone.i_selected))


def test_every_worker_reports_when_it_started(parallel_results):
    """Each result carries the worker's monotonic start, and the workers started within moments of each other."""
    # --- arrange / act ----------------
    _, results = parallel_results
    starts = [result.t_start for result in results]

    # --- assert -----------------------
    assert max(starts) - min(starts) < 60.0
    assert all(result.solution.score_checkpoints[-1].worker_index == result.worker_index for result in results)


def test_the_best_reported_result_wins(parallel_results):
    """The winner is the best-scoring worker, not the first to report."""
    # --- arrange / act ----------------
    _, results = parallel_results
    winner = WorkerResult.best(results)

    # --- assert -----------------------
    assert winner.score == max(result.score for result in results)


def test_one_coordinator_per_worker_is_required():
    """A coordinator count that does not match the worker count is rejected before any worker spawns."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()

    # --- act & assert -----------------
    with (
        SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records,
        pytest.raises(ValueError),
    ):
        run_workers(
            [config.with_seed(1), config.with_seed(2)],
            published_matrix_records,
            _coordinators(config, [1]),
        )


def test_a_group_of_cooperative_workers_solves_and_exchanges():
    """Spawned workers of 1 group run without failures, and each reports a full selection."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()

    # --- act --------------------------
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        results, failures = run_workers(
            [config.with_seed(seed) for seed in _SEEDS], published_matrix_records, _coordinators(config, [3])
        )

    # --- assert -----------------------
    assert failures == []
    assert len(results) == len(_SEEDS)
    assert all(result.i_selected.size == builder._k for result in results)


def test_parallel_solve_renders_coherent_progress(capsys):
    """A rendered parallel solve prints one non-interleaved table and still collects every result."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    reporter = ProgressReporter.from_verbosity(Verbosity.TABULAR, worker_columns=True)

    # --- act --------------------------
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        results, _failures = run_workers(
            [config.with_seed(seed) for seed in _SEEDS],
            published_matrix_records,
            _coordinators(config, [1] * len(_SEEDS)),
            progress_reporter=reporter,
        )

    # --- assert -----------------------
    assert len(results) == len(_SEEDS)
    lines = capsys.readouterr().out.splitlines()
    table_lines = [line for line in lines if line.startswith("|")]
    assert lines == [line for line in lines if line.startswith("|")]  # nothing but table lines: no interleaving
    assert "Worker" in table_lines[0]
    assert "Active" in table_lines[0]
    assert sum("✓" in line for line in table_lines) >= len(_SEEDS)  # every worker got its finishing row


def test_solve_in_worker_runs_in_process():
    """The worker entry point solves and reports, with and without a forwarding reporter."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    messages = queue.Queue()
    requirements = SnapshotRequirements(debug_info=False, selection_hash=True)

    # --- act --------------------------
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        solve_in_worker(
            0,
            config.with_seed(1),
            published_matrix_records,
            _coordinators(config, [1])[0],
            messages,
            None,
        )
        solve_in_worker(
            1,
            config.with_seed(2),
            published_matrix_records,
            _coordinators(config, [1])[0],
            messages,
            requirements,
        )

    # --- assert -----------------------
    received = []
    while not messages.empty():
        received.append(messages.get_nowait())
    results = [message for message in received if isinstance(message, WorkerResult)]
    snapshots = [message for message in received if not isinstance(message, WorkerResult)]
    assert [result.worker_index for result in results] == [0, 1]
    assert len(snapshots) > 0  # only the forwarding-reporter run produced snapshots
    assert all(snapshot.worker_index == 1 for snapshot in snapshots)


class _StubWorker:
    """A stub worker stands in for a worker process, with a fixed liveness and exit code."""

    def __init__(self, alive: bool, exitcode: int | None = None) -> None:
        """Fix the liveness and the exit code; `exitcode` has the same name as on a real worker process."""
        self._alive = alive
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        return self._alive


def test_drain_collects_in_flight_results_of_dead_workers_and_adds_a_failure_for_the_others():
    """A result still in the queue after its worker exited is collected; a worker that sent nothing gets a failure."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    coordinators = _coordinators(config, [1, 1])
    messages = queue.Queue()
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        solve_in_worker(0, config.with_seed(1), published_matrix_records, coordinators[0], messages, None)
    workers = [_StubWorker(alive=False, exitcode=0), _StubWorker(alive=False, exitcode=-9)]
    report_handler = _WorkerReportHandler([coordinator.snapshot_exchanger for coordinator in coordinators], view=None)

    # --- act --------------------------
    report_handler.drain(messages, workers)

    # --- assert -----------------------
    assert [result.worker_index for result in report_handler.results] == [0]
    assert report_handler.failures == [WorkerFailure.from_exit_code(worker_index=1, exit_code=-9)]
    assert report_handler.lost_worker_indices == {1}


@pytest.mark.parametrize("has_view", [True, False])
def test_a_dead_worker_is_marked_lost_once_and_its_barrier_broken(has_view: bool):
    """A worker that stopped without a result is lost: the view hears of it once, and its partition's barrier breaks."""
    # --- arrange ----------------------
    _, config = _builder().prepare_storage_and_config()
    coordinators = _coordinators(config, [2])
    view = None
    if has_view:
        view = ParallelProgressView(ProgressReporter.from_verbosity(Verbosity.TABULAR, worker_columns=True), 2)
    report_handler = _WorkerReportHandler([coordinator.snapshot_exchanger for coordinator in coordinators], view)
    workers = [_StubWorker(alive=True), _StubWorker(alive=False)]

    # --- act --------------------------
    report_handler.notice_dead_workers(workers)
    report_handler.notice_dead_workers(workers)

    # --- assert -----------------------
    assert report_handler.lost_worker_indices == {1}
    assert coordinators[0].snapshot_exchanger._barrier.broken  # the surviving worker no longer waits for it


def test_a_worker_that_stops_after_the_last_check_for_dead_workers_is_marked_lost_too(monkeypatch):
    """The failure that `drain` adds at the end also breaks the barrier, when no earlier check noticed the worker."""
    # --- arrange ----------------------
    _, config = _builder().prepare_storage_and_config()
    coordinators = _coordinators(config, [1])
    report_handler = _WorkerReportHandler([coordinator.snapshot_exchanger for coordinator in coordinators], view=None)
    monkeypatch.setattr(report_handler, "notice_dead_workers", lambda workers: None)

    # --- act --------------------------
    report_handler.drain(queue.Queue(), [_StubWorker(alive=False, exitcode=1)])

    # --- assert -----------------------
    assert report_handler.failures == [WorkerFailure.from_exit_code(worker_index=0, exit_code=1)]
    assert report_handler.lost_worker_indices == {0}


@dataclass(frozen=True)
class _FailingConfig:
    """A picklable stand-in for a SolverConfig whose solver construction raises inside the worker."""

    seed: int = 0

    def build_solver(self, data_matrix_reader) -> None:
        raise RuntimeError("boom: deliberately failing worker")


@dataclass(frozen=True)
class _ProcessKillingConfig:
    """A picklable stand-in for a SolverConfig whose solver construction kills the worker's process."""

    seed: int = 0

    def build_solver(self, data_matrix_reader) -> None:
        """Kill this process with SIGKILL, as the OS does when memory runs out."""
        os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize("group_sizes", [[1, 1, 1], [3]], ids=["independent", "1-group"])
def test_a_failing_worker_is_reported_with_its_traceback(group_sizes: list[int]):
    """A worker whose solve raises reports a WorkerFailure carrying the traceback; the rest still report results.

    In a group, the other workers would wait for the failed one at every exchange; the parent breaks the partition's
    barrier, so they finish their budget without exchanging.
    """
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    configs = [config.with_seed(1), _FailingConfig(), config.with_seed(2)]

    # --- act --------------------------
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        results, failures = run_workers(configs, published_matrix_records, _coordinators(config, group_sizes))

    # --- assert -----------------------
    assert [result.worker_index for result in results] == [0, 2]
    assert [failure.worker_index for failure in failures] == [1]
    assert "boom" in failures[0].error
    assert "RuntimeError" in failures[0].traceback_text


@pytest.mark.parametrize(
    "config_class, expected", [(_FailingConfig, "boom"), (_ProcessKillingConfig, "killed by the OS (exit code -9)")]
)
def test_all_workers_failing_raises_with_the_cause_of_the_first_failure(config_class: type, expected: str):
    """When no worker returns a result, `WorkerResult.best` raises, and the error says why the first worker failed."""
    # --- arrange ----------------------
    builder = _builder()
    distance_storage_plan, config = builder.prepare_storage_and_config()
    configs = [config_class(seed=1), config_class(seed=2)]

    # --- act --------------------------
    with SharedMemoryDataMatrixPublisher(distance_storage_plan.data_matrix_producers) as published_matrix_records:
        results, failures = run_workers(configs, published_matrix_records, _coordinators(config, [1] * len(configs)))

    # --- assert -----------------------
    assert results == []
    assert len(failures) == 2

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="every worker failed") as exc_info:
        WorkerResult.best(results, failures)
    assert expected in str(exc_info.value)
