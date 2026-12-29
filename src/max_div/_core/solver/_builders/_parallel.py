"""A parallel-solver builder configures and builds several solvers over one problem."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Self, cast

from max_div._core._utils import deterministic_hash_int64
from max_div._core.distance_storage import DistanceStoragePlan
from max_div._core.problem import MaxDivProblem
from max_div._core.solver._duration import E2eBudget, TargetDuration
from max_div._core.solver._parallel import (
    DEFAULT_GROUP_MERGE_RATE,
    GROUP_MERGE_RATE_BOUNDS,
    ExchangeIntervalRule,
    ParallelMaxDivSolver,
    WorkerConfig,
    WorkerGrouping,
    default_group_count,
    default_worker_count,
    warn_about_worker_count,
)
from max_div._core.solver._presets import get_preset_strategies
from max_div._core.solver._solver_config import SolverConfig
from max_div._core.solver._solver_step import InitializationStep

from ._base import SolverBuilderBase


class ParallelMaxDivSolverBuilder(SolverBuilderBase):
    """A parallel-solver builder configures several workers over one problem, and the best result wins.

    There is no `with_preset`: a preset belongs to a worker (`WorkerConfig`), and workers may run
    different ones.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, problem: MaxDivProblem) -> None:
        """Configure a parallel solve over the given problem.

        Args:
            problem: The MaxDivProblem every worker solves.
        """
        super().__init__(problem)
        self._worker_configs: list[WorkerConfig] = []
        self._worker_grouping: WorkerGrouping | None = None
        self._target_duration: TargetDuration | None = None

    # --------------------------------------------------------------------------
    #  Builder API
    # --------------------------------------------------------------------------
    def with_workers(
        self,
        target_duration: TargetDuration,
        n_workers: int | None = None,
        group_merge_rate: float = DEFAULT_GROUP_MERGE_RATE,
    ) -> Self:
        """Set `n_workers` default workers with the **dynamic** grouping.

        The workers run side by side and the best result wins; their grouping consolidates from
        one group per worker toward a single all-worker group (see `WorkerGrouping.dynamic`).
        `with_custom_worker_groups` is the alternative for a fixed grouping or per-worker
        configurations.

        Args:
            target_duration: the budget each worker runs for (see `TargetDuration`).
            n_workers: how many workers solve; omitting it uses `default_worker_count()`.
            group_merge_rate: how soon the groups merge (see `PowerLawGroupMerge`): 1 decreases
                the group count linearly over the budget, and a larger rate starts the solve
                with the count dropping that many times faster.

        Raises:
            ValueError: If `group_merge_rate` falls outside `GROUP_MERGE_RATE_BOUNDS`.
        """
        lowest, highest = GROUP_MERGE_RATE_BOUNDS
        if not (lowest <= group_merge_rate <= highest):
            raise ValueError(f"group_merge_rate must lie within [{lowest}, {highest}]; got {group_merge_rate}.")
        self._target_duration = target_duration
        n = default_worker_count() if n_workers is None else n_workers
        self._worker_configs = [WorkerConfig() for _ in range(n)]
        self._worker_grouping = WorkerGrouping.dynamic(n, group_merge_rate)
        return self

    def with_custom_worker_groups(
        self,
        target_duration: TargetDuration,
        workers: int | Sequence[WorkerConfig] | Sequence[Sequence[WorkerConfig]] | None = None,
        n_groups: int | None = None,
    ) -> Self:
        """Set custom worker configurations and a **fixed** grouping, kept for the whole solve.

        Presets differ in iteration speed, so when workers run different ones a wall-clock
        budget keeps them to the same real time where an iteration count would not.  Groups of
        one make workers fully independent — `n_groups` equal to the worker count puts every
        worker in a group of one.

        Args:
            target_duration: the budget each worker runs for (see `TargetDuration`).
            workers: an integer runs the default configuration that many times; a flat sequence
                gives one configuration per worker; a nested sequence gives one inner
                sequence per group, fixing both grouping and configurations; omitting it
                uses `default_worker_count()`.
            n_groups: number of groups; only combines with an integer (or omitted) `workers` —
                a nested sequence carries its own grouping.  Omitting it uses
                `default_group_count()`.

        Raises:
            ValueError: If `n_groups` accompanies a sequence form, falls outside 1..worker count,
                or the sequence mixes configurations and groups.
        """
        self._target_duration = target_duration
        if workers is None:
            workers = default_worker_count()
        if isinstance(workers, int):
            self._worker_configs = [WorkerConfig() for _ in range(workers)]
            self._worker_grouping = WorkerGrouping.fixed(_resolve_group_sizes(workers, n_groups))
        elif any(isinstance(entry, WorkerConfig) for entry in workers):
            if not all(isinstance(entry, WorkerConfig) for entry in workers):
                raise ValueError("Workers must be all configurations (flat) or all groups (nested), not a mix.")
            if n_groups is not None:
                raise ValueError(
                    "n_groups only combines with an integer worker count; a flat sequence uses the default grouping."
                )
            self._worker_configs = [cast("WorkerConfig", entry) for entry in workers]
            self._worker_grouping = WorkerGrouping.fixed(_resolve_group_sizes(len(self._worker_configs), None))
        else:
            if n_groups is not None:
                raise ValueError(
                    "n_groups only combines with an integer worker count; a nested sequence carries its own grouping."
                )
            groups = [list(cast("Sequence[WorkerConfig]", group)) for group in workers]
            if any(not group for group in groups):
                # the empty group is rejected here, so that the error names the user's input
                raise ValueError("Worker groups must not be empty; drop the empty inner sequence(s).")
            self._worker_configs = [config for group in groups for config in group]
            self._worker_grouping = WorkerGrouping.fixed([len(group) for group in groups])
        return self

    # --------------------------------------------------------------------------
    #  Build
    # --------------------------------------------------------------------------
    def build(self) -> ParallelMaxDivSolver:
        """Build the parallel solver: one solver configuration per worker over data matrices that they will share.

        When the distance storage plan checks that the data matrices fit in physical memory, it also
        counts the arrays that already exist, such as the user's vectors or distances, because
        publishing them into shared memory copies them.

        It issues a `DistanceStorageWarning` when the solve allocates full matrices and its data matrices
        together take most of the machine's physical memory.

        Raises:
            ValueError: If any of these holds:

                - no workers were configured;
                - `with_initial_selection` was combined with a `WorkerConfig` that sets its own
                  `init_strategy`;
                - `with_distance_storage` was given a `per_distance` metric that the solve does not use;
                - the storage type is LAZY on a distance-input problem;
                - the data matrices cannot fit in physical memory at all.
        """
        if self._target_duration is None or self._worker_grouping is None or not self._worker_configs:
            raise ValueError("A parallel solver needs workers; call with_workers or with_custom_worker_groups first.")
        warn_about_worker_count(len(self._worker_configs))
        # the initial selection goes into each worker's configuration, so each `WorkerSummary` reports it
        worker_configs = [
            replace(
                worker,
                init_strategy=self._resolve_init_strategy_override(self._hot_start_strategy, worker.init_strategy),
            )
            for worker in self._worker_configs
        ]
        distance_storage_plan = self._decide_distance_storage_plan(are_adopted_arrays_copied=True)
        e2e_budget = self._resolve_e2e_budget()
        return ParallelMaxDivSolver(
            data_matrix_producers=distance_storage_plan.data_matrix_producers,
            worker_configs=worker_configs,
            solver_configs=[
                self._solver_config_for(index, worker, self._target_duration, distance_storage_plan, e2e_budget)
                for index, worker in enumerate(worker_configs)
            ],
            worker_grouping=self._worker_grouping,
            exchange_interval_rule=ExchangeIntervalRule.for_budget(self._target_duration),
        )

    def _solver_config_for(
        self,
        index: int,
        worker: WorkerConfig,
        duration: TargetDuration,
        distance_storage_plan: DistanceStoragePlan,
        e2e_budget: "E2eBudget | None",
    ) -> SolverConfig:
        """Return the solver configuration for one worker.

        Worker seeds are derived from the parallel solver's seed, so one seed determines every
        worker's search while the workers still search differently; under an iteration budget the whole
        parallel solve then repeats exactly.

        The derivation reduces the hash to an int64 because the seed is reported back for replaying
        a worker on its own, and the derivation hashes a fixed label together with the seed and the worker
        index, so a worker seed cannot coincide with a seed derived from the same values elsewhere.
        """
        init_strategy, optim_steps = get_preset_strategies(
            worker.preset, duration, has_constraints=bool(self._constraints)
        )
        return SolverConfig(
            n=self._n,
            k=self._k,
            diversity_objectives=distance_storage_plan.diversity_objectives,
            constraints=self._constraints,
            solver_steps=[InitializationStep(worker.init_strategy or init_strategy), *optim_steps],
            seed=int(deterministic_hash_int64(("parallel_worker_seed", self._seed, index))),
            constraint_penalty=self._constraint_penalty,
            distance_storage=distance_storage_plan.distance_storage,
            e2e_budget=e2e_budget,
            intermediate_selections_enabled=self._intermediate_selections_enabled,
        )


def _resolve_group_sizes(n_workers_total: int, n_groups: int | None) -> list[int]:
    """Return the group sizes for a worker total, splitting any remainder over the first groups.

    Args:
        n_workers_total: the number of workers to split into groups.
        n_groups: number of groups; `default_group_count(n_workers_total)` if None.

    Raises:
        ValueError: If `n_groups` falls outside 1..`n_workers_total`.
    """
    if n_groups is None:
        n_groups = default_group_count(n_workers_total)
    elif not 1 <= n_groups <= n_workers_total:
        raise ValueError(f"n_groups must be between 1 and the worker count ({n_workers_total}); got {n_groups}.")
    base, remainder = divmod(n_workers_total, n_groups)
    return [base + 1 if group < remainder else base for group in range(n_groups)]
