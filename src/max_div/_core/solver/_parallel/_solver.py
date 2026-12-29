"""The parallel solver runs several workers over shared data matrices and returns the best result they reach."""

import os
import warnings
from collections.abc import Mapping
from dataclasses import fields

from max_div._core._warnings import ParallelSolvingWarning
from max_div._core.distance_storage import DataMatrixProducer, SharedMemoryDataMatrixPublisher
from max_div._core.solver._progress_reporting import ProgressReporter, Verbosity
from max_div._core.solver._solution import MaxDivSolution
from max_div._core.solver._solver_config import SolverConfig

from ._coordinator import WorkerCoordinator
from ._exchange_interval_rule import ExchangeIntervalRule
from ._executor import run_workers
from ._result import WorkerFailure, WorkerResult
from ._shared_solve_timeline import SharedSolveTimeline
from ._solution import ParallelMaxDivSolution, WorkerSummary
from ._worker_config import WorkerConfig
from ._worker_grouping import WorkerGrouping


class ParallelMaxDivSolver:
    """A parallel solver solves one problem with several workers at once, returning the best selection.

    `ParallelMaxDivSolverBuilder` builds this solver, and is where the workers and the shared
    settings are configured.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        data_matrix_producers: Mapping[int, DataMatrixProducer],
        worker_configs: list[WorkerConfig],
        solver_configs: list[SolverConfig],
        worker_grouping: WorkerGrouping,
        exchange_interval_rule: ExchangeIntervalRule,
    ) -> None:
        """Hold the producers of the shared data matrices and one configuration per worker.

        Args:
            data_matrix_producers: the producer of every data matrix that the workers' distance stores
                read, by matrix id; `solve` produces each one into shared memory.
            worker_configs: what each worker runs, reported back in the solution.
            solver_configs: the solver each worker assembles, in the same order.
            worker_grouping: the workers' groups and exchange partitions; its partitions hold every
                worker once.
            exchange_interval_rule: the rule that gives every worker the iterations between its
                exchanges.
        """
        self._data_matrix_producers = data_matrix_producers
        self._worker_configs = worker_configs
        self._solver_configs = solver_configs
        self._worker_grouping = worker_grouping
        self._exchange_interval_rule = exchange_interval_rule

    # --------------------------------------------------------------------------
    #  API
    # --------------------------------------------------------------------------
    def solve(self, verbosity: int | Verbosity = Verbosity.TABULAR) -> ParallelMaxDivSolution:
        """Run every worker over shared data matrices and return the best result, with every worker summarized.

        The data matrices are produced once, into shared memory, and released when the last worker is done.

        Args:
            verbosity: (int | Verbosity) The verbosity level, with the same levels as a single
                solve (see `Verbosity`), rendered as one combined live view over all
                workers (see `ParallelProgressView`). The default differs from a single
                solve's progress bar because parallel runs are typically longer.

        Raises:
            ValueError: If any of these holds:

                - no worker reported a result, which means every one of them failed;
                - the storage type is FULL_MATRIX_16BIT and the distance metric gives an infinite, NaN or
                  negative distance, which a 16-bit matrix cannot hold.
        """
        progress_reporter = ProgressReporter.from_verbosity(verbosity, worker_columns=True)
        # The budget starts counting before the distances are computed, so it charges the whole
        # setup; the workers receive the started copy and read it against their own (machine-wide)
        # clock.
        solver_configs = self._solver_configs
        if solver_configs[0].e2e_budget is not None:
            e2e_budget = solver_configs[0].e2e_budget.started()
            solver_configs = [config.with_e2e_budget(e2e_budget) for config in solver_configs]
        coordinators = WorkerCoordinator.for_each_worker(
            self._worker_grouping,
            self._exchange_interval_rule,
            k=solver_configs[0].k,
            score_length=solver_configs[0].score_length,
        )
        with SharedMemoryDataMatrixPublisher(self._data_matrix_producers) as published_matrix_records:
            results, failures = run_workers(
                solver_configs,
                published_matrix_records,
                coordinators,
                progress_reporter=progress_reporter,
            )
        if failures and results:
            # some workers returned a result and some failed: warn about the partial failure,
            # and still return the best result that could be retrieved
            failed = ", ".join(f"{failure.worker_index} ({failure.error})" for failure in failures)
            message = (
                f"{len(failures)} of {len(solver_configs)} parallel workers failed and were left out "
                f"of the result: worker(s) {failed}."
            )
            if any(failure.was_killed for failure in failures):
                message += f" {WorkerFailure.LIKELY_CAUSE_WHEN_KILLED}"
            warnings.warn(message, ParallelSolvingWarning, stacklevel=2)
        winner = WorkerResult.best(results, failures)
        timeline = SharedSolveTimeline.from_worker_results(results)
        summaries = [
            WorkerSummary(
                worker_index=result.worker_index,
                config=self._worker_configs[result.worker_index],
                seed=result.seed,
                score=result.score,
                elapsed=result.elapsed,
                has_best_score=result.score == winner.score,
                t_start_offset_sec=timeline.start_offsets[result.worker_index],
            )
            for result in results
        ]
        inherited = {field.name: getattr(winner.solution, field.name) for field in fields(MaxDivSolution)}
        # the selection is the winner's; the trace follows the best score across all workers
        inherited["score_checkpoints"] = timeline.best_known_checkpoints()
        return ParallelMaxDivSolution(
            **inherited,
            workers=summaries,
            winning_worker=winner.worker_index,
            initial_worker_groups=self._worker_grouping.initial_assignment,
            worker_group_changes=timeline.group_changes,
        )


def warn_about_worker_count(n_workers: int) -> None:
    """Warn when there are too few workers to help, or more workers than cores."""
    # stacklevel 3 points at the caller of build, two frames up
    if n_workers < 2:
        warnings.warn(
            f"A parallel solve with {n_workers} worker cannot do better than solving once; "
            "use MaxDivSolverBuilder for a single solve, or configure more workers.",
            ParallelSolvingWarning,
            stacklevel=3,
        )
        return
    n_cores = os.cpu_count() or 1
    if n_workers > n_cores:
        warnings.warn(
            f"A parallel solve with {n_workers} workers on {n_cores} cores makes the workers share cores, "
            "so each searches less than it would with fewer of them.",
            ParallelSolvingWarning,
            stacklevel=3,
        )


def default_worker_count() -> int:
    """Return the default worker count when the caller names none.

    The default configuration is cooperative, and cooperation converts extra workers into shared
    search progress — so more cores in use keep paying off, and the default takes 3/4 of the
    logical cores where purely independent workers would justify only half.
    """
    return max(2, (os.cpu_count() or 2) * 3 // 4)


def default_group_count(n_workers_total: int) -> int:
    """Return the group count `with_custom_worker_groups` uses when given none: nearest a quarter of the total.

    Groups of about four workers matched one all-worker group's result quality in benchmarks while
    spreading the risk of a bad seed over several independent groups.  Rounding to the nearest count keeps
    every group's size between 3 and 5; five workers or fewer form a single group.
    """
    return max(1, (n_workers_total + 2) // 4)
