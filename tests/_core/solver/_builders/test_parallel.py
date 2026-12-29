import os
import signal
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pytest

from max_div._core._warnings import ParallelSolvingWarning
from max_div._core.problem import MaxDivProblem
from max_div._core.solver._builders import MaxDivSolverBuilder, ParallelMaxDivSolverBuilder
from max_div._core.solver._builders._parallel import _resolve_group_sizes
from max_div._core.solver._duration import TargetDuration, iterations, seconds
from max_div._core.solver._parallel import (
    DEFAULT_GROUP_MERGE_RATE,
    FixedExchangeIntervalRule,
    FixedGroupCount,
    ParallelMaxDivSolution,
    PowerLawGroupMerge,
    SpeedAdaptiveExchangeIntervalRule,
    WorkerConfig,
    default_group_count,
    default_worker_count,
)
from max_div._core.solver._presets import SolverPreset
from max_div._core.solver._progress_reporting import Verbosity
from max_div._core.solver._strategies import InitializationStrategy
from max_div._core.solver._strategies._initialization._init_given_selection import InitGivenSelection

_BUDGET = iterations(120)


def _problem() -> MaxDivProblem:
    """Return a problem small enough to solve several times over in a test."""
    return MaxDivProblem.new(np.random.default_rng(20260809).random((80, 3)).astype(np.float32), k=8)


def _solve_dynamic(n_workers: int, seed: int = 5, *, budget: TargetDuration = _BUDGET) -> ParallelMaxDivSolution:
    """Solve the shared test problem on the dynamic path, with the given worker count and budget."""
    builder = ParallelMaxDivSolverBuilder(_problem()).with_seed(seed)
    return builder.with_workers(budget, n_workers).build().solve()


def _solve_custom(workers, seed: int = 5, n_groups: int | None = None) -> ParallelMaxDivSolution:
    """Solve the shared test problem on the custom fixed-grouping path."""
    builder = ParallelMaxDivSolverBuilder(_problem()).with_seed(seed)
    return builder.with_custom_worker_groups(_BUDGET, workers, n_groups=n_groups).build().solve()


# ==================================================================================================
#  Solving
# ==================================================================================================
@pytest.mark.parametrize("budget", [_BUDGET, seconds(1.0)])
def test_a_parallel_solve_returns_an_ordinary_solution(budget):
    """The winner is a MaxDivSolution, so code written for a single solve keeps working."""
    # --- arrange / act ----------------
    solution = _solve_dynamic(2, budget=budget)

    # --- assert -----------------------
    assert solution.i_selected.size == 8
    assert solution.score.diversity > 0.0
    assert solution.duration.n_iterations > 0


def test_the_checkpoints_trace_the_best_score_across_workers():
    """A parallel solution's checkpoints climb to the winner's score, each naming the worker and group that held it."""
    # --- arrange / act ----------------
    solution = _solve_dynamic(2)
    checkpoints = solution.score_checkpoints

    # --- assert -----------------------
    assert checkpoints[-1].score == solution.workers[solution.winning_worker].score
    assert all(earlier.score <= later.score for earlier, later in pairwise(checkpoints))
    assert all(earlier.elapsed.t_elapsed_sec <= later.elapsed.t_elapsed_sec for earlier, later in pairwise(checkpoints))
    assert {checkpoint.worker_index for checkpoint in checkpoints} <= {
        worker.worker_index for worker in solution.workers
    }
    assert all(checkpoint.group_index is not None for checkpoint in checkpoints)


def test_every_worker_is_summarized():
    """Each worker reports what it ran, what it scored, and whether it reached the best score."""
    # --- arrange / act ----------------
    solution = _solve_custom([WorkerConfig(preset=SolverPreset.SMART), WorkerConfig(preset=SolverPreset.GUIDED)])

    # --- assert -----------------------
    assert [worker.worker_index for worker in solution.workers] == [0, 1]
    assert [worker.config.preset for worker in solution.workers] == [SolverPreset.SMART, SolverPreset.GUIDED]
    assert solution.workers[solution.winning_worker].has_best_score


def test_worker_summaries_record_when_each_worker_started():
    """Every summary carries its worker's start on the shared axis, non-negative, with the earliest worker at zero."""
    # --- arrange / act ----------------
    solution = _solve_dynamic(3)
    offsets = [worker.t_start_offset_sec for worker in solution.workers]

    # --- assert -----------------------
    assert all(offset >= 0.0 for offset in offsets)
    assert min(offsets) == 0.0


def test_workers_may_differ_by_initialization_alone():
    """Two workers can run one preset from different starting points, which a preset name cannot express."""
    # --- arrange ----------------------
    workers = [
        WorkerConfig(preset=SolverPreset.SMART),
        WorkerConfig(preset=SolverPreset.SMART, init_strategy=InitializationStrategy.farthest_point()),
    ]

    # --- act --------------------------
    solution = _solve_custom(workers)

    # --- assert -----------------------
    assert solution.workers[0].config.init_strategy is None
    assert solution.workers[1].config.init_strategy is not None


def test_workers_at_the_best_score_are_counted():
    """The count says how many workers tied for best; when every worker ties, the parallel solve did not help."""
    # --- arrange / act ----------------
    solution = _solve_dynamic(3)

    # --- assert -----------------------
    counted = solution.n_workers_with_best_score
    assert counted == sum(1 for worker in solution.workers if worker.has_best_score)
    assert 1 <= counted <= len(solution.workers)


# ==================================================================================================
#  Seeds
# ==================================================================================================
def test_one_seed_reproduces_an_independent_set_of_workers():
    """An independent set of workers repeated from one seed selects the same items and seeds each worker alike."""
    # --- arrange / act ----------------
    first, second = _solve_custom(2, n_groups=2), _solve_custom(2, n_groups=2)

    # --- assert -----------------------
    np.testing.assert_array_equal(first.i_selected, second.i_selected)
    assert [worker.seed for worker in first.workers] == [worker.seed for worker in second.workers]


def test_workers_are_seeded_differently_from_each_other():
    """Derived seeds differ per worker, so the workers search differently."""
    # --- arrange / act ----------------
    seeds = [worker.seed for worker in _solve_dynamic(4).workers]

    # --- assert -----------------------
    assert len(set(seeds)) == len(seeds)


def test_a_worker_can_be_replayed_on_its_own():
    """An independent worker's preset and seed reproduce its selection in a single solve.

    Nested singleton groups make every worker independent; a cooperative worker's trajectory
    depends on its group mates, so only independent workers carry this replay contract.
    """
    # --- arrange ----------------------
    solution = _solve_custom([[WorkerConfig(preset=SolverPreset.SMART)], [WorkerConfig(preset=SolverPreset.GUIDED)]])
    winner = solution.workers[solution.winning_worker]

    # --- act --------------------------
    replayed = (
        MaxDivSolverBuilder(_problem())
        .with_preset(_BUDGET, winner.config.preset)
        .with_seed(winner.seed)
        .build()
        .solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    np.testing.assert_array_equal(np.sort(replayed.i_selected), np.sort(solution.i_selected))


# ==================================================================================================
#  Guardrails
# ==================================================================================================
def test_a_single_worker_warns():
    """One worker cannot beat a single solve, so configuring one worker warns."""
    # --- arrange / act / assert -------
    with pytest.warns(ParallelSolvingWarning, match="cannot do better than solving once"):
        ParallelMaxDivSolverBuilder(_problem()).with_workers(_BUDGET, 1).build()


def test_more_workers_than_cores_warns(monkeypatch: pytest.MonkeyPatch):
    """Configuring more workers than cores warns, because the workers then share cores."""
    # --- arrange ----------------------
    monkeypatch.setattr("max_div._core.solver._parallel._solver.os.cpu_count", lambda: 2)

    # --- act / assert -----------------
    with pytest.warns(ParallelSolvingWarning, match="share cores"):
        ParallelMaxDivSolverBuilder(_problem()).with_workers(_BUDGET, 4).build()


def test_building_without_workers_is_rejected():
    """A parallel solver with no workers is a configuration error rather than an empty run."""
    # --- arrange / act / assert -------
    with pytest.raises(ValueError, match="needs workers"):
        ParallelMaxDivSolverBuilder(_problem()).build()


# ==================================================================================================
#  Default worker count
# ==================================================================================================
def test_omitting_the_count_uses_the_default(monkeypatch: pytest.MonkeyPatch):
    """With no worker count given, the parallel solver runs 3/4 of the logical cores (here 8 * 3/4 = 6)."""
    # --- arrange ----------------------
    monkeypatch.setattr("max_div._core.solver._parallel._solver.os.cpu_count", lambda: 8)

    # --- act --------------------------
    solution = ParallelMaxDivSolverBuilder(_problem()).with_seed(5).with_workers(_BUDGET).build().solve()

    # --- assert -----------------------
    assert len(solution.workers) == 6


@pytest.mark.parametrize(
    "logical,expected",
    [(16, 12), (12, 9), (8, 6), (4, 3), (2, 2), (1, 2), (None, 2)],
)
def test_default_worker_count_is_three_quarters_of_the_cores_at_least_two(
    monkeypatch: pytest.MonkeyPatch, logical, expected
):
    """The count is 3/4 of the logical cores, floored at two; an unknown core count also falls back to two."""
    # --- arrange ----------------------
    monkeypatch.setattr("max_div._core.solver._parallel._solver.os.cpu_count", lambda: logical)

    # --- act / assert -----------------
    assert default_worker_count() == expected


# ==================================================================================================
#  Groups
# ==================================================================================================
@pytest.mark.parametrize(
    "total,expected",
    [(1, 1), (2, 1), (5, 1), (6, 2), (8, 2), (9, 2), (10, 3), (11, 3), (12, 3), (16, 4), (48, 12)],
)
def test_default_group_count(total, expected):
    """The default is the group count nearest total/4: sizes stay 3-5, five workers or fewer stay one group."""
    # --- act / assert -----------------
    assert default_group_count(total) == expected


@pytest.mark.parametrize(
    "total,n_groups,expected",
    [(4, 2, [2, 2]), (5, 2, [3, 2]), (7, 3, [3, 2, 2]), (3, 3, [1, 1, 1]), (3, None, [3])],
)
def test_group_sizes_split_the_remainder_over_the_first_groups(total, n_groups, expected):
    """An uneven split hands the extra workers to the first groups, deterministically."""
    # --- act / assert -----------------
    assert _resolve_group_sizes(total, n_groups) == expected


def test_group_count_outside_the_worker_count_is_rejected():
    """A group count below 1 or above the worker count is a configuration error."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem())

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="n_groups"):
        builder.with_custom_worker_groups(_BUDGET, 4, n_groups=5)
    with pytest.raises(ValueError, match="n_groups"):
        builder.with_custom_worker_groups(_BUDGET, 4, n_groups=0)


def test_group_count_only_combines_with_an_integer_worker_count():
    """Sequence worker forms carry their own grouping, so combining them with n_groups is rejected."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem())

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="integer worker count"):
        builder.with_custom_worker_groups(_BUDGET, [WorkerConfig(), WorkerConfig()], n_groups=1)
    with pytest.raises(ValueError, match="integer worker count"):
        builder.with_custom_worker_groups(_BUDGET, [[WorkerConfig()], [WorkerConfig()]], n_groups=2)


def test_mixing_configurations_and_groups_is_rejected():
    """A workers sequence must be all configurations or all groups, never a mix of both."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem())

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="not a mix"):
        builder.with_custom_worker_groups(_BUDGET, [WorkerConfig(), [WorkerConfig()]])


def test_an_empty_inner_group_is_rejected():
    """An empty inner group would desynchronize the grouping from the assignment table, killing workers at startup."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem())

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="must not be empty"):
        builder.with_custom_worker_groups(_BUDGET, [[WorkerConfig()], [], [WorkerConfig()]])


def test_a_nested_sequence_fixes_grouping_and_configurations():
    """Each inner sequence becomes one group, at its own size, with its own worker configurations."""
    # --- arrange ----------------------
    groups = [
        [WorkerConfig(preset=SolverPreset.SMART), WorkerConfig(preset=SolverPreset.THOROUGH)],
        [WorkerConfig(preset=SolverPreset.SMART)],
    ]

    # --- act --------------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_custom_worker_groups(_BUDGET, groups).build()

    # --- assert -----------------------
    assert solver._worker_grouping.initial_assignment == [0, 0, 1]
    assert [worker.preset for worker in solver._worker_configs] == [
        SolverPreset.SMART,
        SolverPreset.THOROUGH,
        SolverPreset.SMART,
    ]


def test_a_cooperative_group_solves():
    """A group of cooperating workers produces an ordinary, valid solution."""
    # --- arrange / act ----------------
    solution = _solve_custom(2, n_groups=1)

    # --- assert -----------------------
    assert solution.i_selected.size == 8
    assert len(solution.workers) == 2


@pytest.mark.parametrize(
    "budget, expected_rule_type",
    [(iterations(200), FixedExchangeIntervalRule), (seconds(10.0), SpeedAdaptiveExchangeIntervalRule)],
)
def test_the_exchange_interval_rule_follows_the_budget_type(budget, expected_rule_type):
    """An iteration budget gets the fixed interval rule, a time budget the speed-adaptive one."""
    # --- arrange / act ----------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_custom_worker_groups(budget, 3, n_groups=2).build()

    # --- assert -----------------------
    assert isinstance(solver._exchange_interval_rule, expected_rule_type)


# ==================================================================================================
#  Dynamic grouping
# ==================================================================================================
@pytest.mark.parametrize("budget", [seconds(10.0), iterations(200)])
def test_with_workers_uses_dynamic_grouping_for_any_budget_kind(budget):
    """with_workers is the dynamic path: workers start in groups of one and cooperate, whatever the budget kind."""
    # --- act --------------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_workers(budget, 8).build()

    # --- assert -----------------------
    (exchange_partition,) = solver._worker_grouping.partitions
    assert isinstance(exchange_partition.merge_schedule, PowerLawGroupMerge)
    assert solver._worker_grouping.initial_assignment == list(range(8))


@pytest.mark.parametrize("group_merge_rate", [None, 3.0])
def test_with_workers_builds_a_power_law_schedule_at_the_given_rate(group_merge_rate):
    """The solver's schedule is a power law over the worker count at the given rate, or the default when omitted."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem())
    if group_merge_rate is None:
        builder = builder.with_workers(seconds(10.0), 4)
    else:
        builder = builder.with_workers(seconds(10.0), 4, group_merge_rate=group_merge_rate)
    expected = PowerLawGroupMerge(4, group_merge_rate if group_merge_rate is not None else DEFAULT_GROUP_MERGE_RATE)

    # --- act --------------------------
    schedule = builder.build()._worker_grouping.partitions[0].merge_schedule

    # --- assert -----------------------
    assert [schedule.group_count(f / 10) for f in range(11)] == [expected.group_count(f / 10) for f in range(11)]


@pytest.mark.parametrize("group_merge_rate", [0.5, 0.999, 10.001, 25.0])
def test_with_workers_rejects_a_group_merge_rate_outside_the_bounds(group_merge_rate):
    """A rate outside GROUP_MERGE_RATE_BOUNDS is rejected at configuration, naming the bounds."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match="group_merge_rate must lie within"):
        ParallelMaxDivSolverBuilder(_problem()).with_workers(seconds(10.0), 4, group_merge_rate=group_merge_rate)


@pytest.mark.parametrize(
    "workers",
    [
        8,
        [WorkerConfig(), WorkerConfig()],
        [[WorkerConfig()], [WorkerConfig()]],
    ],
)
def test_custom_worker_groups_are_fixed(workers):
    """with_custom_worker_groups is the fixed path, whichever worker form it is given."""
    # --- act --------------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_custom_worker_groups(seconds(10.0), workers).build()

    # --- assert -----------------------
    assert all(
        isinstance(exchange_partition.merge_schedule, FixedGroupCount)
        for exchange_partition in solver._worker_grouping.partitions
    )


def test_custom_worker_groups_default_to_groups_of_about_four():
    """Without an explicit count, the fixed path groups an integer worker count by default_group_count."""
    # --- act --------------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_custom_worker_groups(seconds(10.0), 8).build()

    # --- assert -----------------------
    assert solver._worker_grouping.initial_assignment == [0, 0, 0, 0, 1, 1, 1, 1]


# The budget is in iterations, because a time budget can run out before a group dissolves, meaning that its workers
# move to another group. Groups dissolve only when the workers exchange results, and a worker's time budget keeps
# running while it waits for a slower worker.
def test_a_dynamic_solve_on_an_iteration_budget_records_its_dissolutions():
    """A dynamic solve on an iteration budget returns a full selection and records the group that dissolved."""
    # --- arrange ----------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_seed(5).with_workers(iterations(200), 2).build()

    # --- act --------------------------
    solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert solution.i_selected.size == 8
    assert solution.initial_worker_groups == [0, 1]
    (change,) = solution.worker_group_changes  # two groups consolidate into one
    assert change.reassignments  # the freed worker was re-pointed
    assert change.n_alive_groups_after == 1
    assert 0.0 <= change.elapsed.t_elapsed_sec <= solution.duration.t_elapsed_sec


def _record_of(solution: ParallelMaxDivSolution) -> dict:
    """Return what a seeded parallel solve must repeat: the selection, each worker's result, and the group changes."""
    return {
        "i_selected": sorted(solution.i_selected.tolist()),
        "workers": [(w.worker_index, w.score, w.elapsed.n_iterations) for w in solution.workers],
        "group_changes": [
            (c.dissolved_group, c.n_alive_groups_after, c.reassignments, c.elapsed.n_iterations)
            for c in solution.worker_group_changes
        ],
    }


# 6 workers on CI runners with fewer cores share cores, so the workers' timing varies; the results must not.
@pytest.mark.filterwarnings("ignore::max_div._core._warnings.ParallelSolvingWarning")
@pytest.mark.parametrize(
    "configure_workers",
    [
        lambda builder: builder.with_workers(iterations(300), 6),
        lambda builder: builder.with_custom_worker_groups(iterations(300), 6, n_groups=2),
    ],
    ids=["dynamic", "fixed"],
)
def test_a_seeded_solve_on_an_iteration_budget_repeats_exactly(configure_workers):
    """Repeated solves from 1 seed agree on the selection, each worker's score and iterations, and the group changes."""
    # --- arrange ----------------------
    builder = configure_workers(ParallelMaxDivSolverBuilder(_problem()).with_seed(11))

    # --- act --------------------------
    first = builder.build().solve(verbosity=Verbosity.SILENT)
    second = builder.build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert _record_of(first) == _record_of(second)


def test_a_budget_spent_during_setup_leaves_the_grouping_untouched():
    """With no optimization batches, the only exchange finds the budget spent, so no dissolution fires."""
    # --- arrange ----------------------
    solver = (
        ParallelMaxDivSolverBuilder(_problem())
        .with_seed(5)
        .with_workers(seconds(0.01), 2)
        .with_end_to_end_budget()
        .build()
    )

    # --- act --------------------------
    solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert solution.i_selected.size == 8
    assert solution.worker_group_changes == []


# ==================================================================================================
#  Initial selection
# ==================================================================================================
_INITIAL_SELECTION = [70, 3, 41, 12, 58, 0, 27, 66]  # the selection holds k=8 of the n=80 items in _problem()


@pytest.mark.parametrize(
    "configure_workers",
    [
        lambda builder: builder.with_workers(_BUDGET, 3),
        lambda builder: builder.with_custom_worker_groups(
            _BUDGET, [WorkerConfig(preset=SolverPreset.SMART), WorkerConfig(preset=SolverPreset.GUIDED)]
        ),
    ],
    ids=["dynamic", "custom"],
)
def test_every_worker_starts_from_the_initial_selection(configure_workers):
    """Every worker's first step is the initial selection, and its configuration reports it."""
    # --- arrange ----------------------
    builder = configure_workers(ParallelMaxDivSolverBuilder(_problem()).with_initial_selection(_INITIAL_SELECTION))

    # --- act --------------------------
    solver = builder.build()

    # --- assert -----------------------
    assert all(isinstance(config.solver_steps[0]._strategy, InitGivenSelection) for config in solver._solver_configs)
    assert all(isinstance(worker.init_strategy, InitGivenSelection) for worker in solver._worker_configs)


def test_a_hot_started_parallel_solve_completes():
    """Workers in their own processes receive the initial selection and solve from it."""
    # --- arrange / act ----------------
    builder = ParallelMaxDivSolverBuilder(_problem()).with_initial_selection(_INITIAL_SELECTION)
    solution = builder.with_workers(_BUDGET, 2).build().solve()

    # --- assert -----------------------
    assert solution.i_selected.size == 8
    assert all(isinstance(worker.config.init_strategy, InitGivenSelection) for worker in solution.workers)


def test_an_initial_selection_and_a_worker_initialization_conflict():
    """A worker with its own initialization would have 2 starting points, so building is rejected."""
    # --- arrange ----------------------
    workers = [WorkerConfig(), WorkerConfig(init_strategy=InitializationStrategy.farthest_point())]
    builder = (
        ParallelMaxDivSolverBuilder(_problem())
        .with_initial_selection(_INITIAL_SELECTION)
        .with_custom_worker_groups(_BUDGET, workers)
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="conflicts with an explicitly set initialization strategy"):
        builder.build()


# ==================================================================================================
#  End-to-end budget
# ==================================================================================================
def test_an_end_to_end_budget_requires_a_time_budget():
    """An iteration count cannot bound the store build and worker setup, so build() rejects the aggregation."""
    # --- arrange / act / assert -------
    with pytest.raises(ValueError, match="requires a time budget"):
        ParallelMaxDivSolverBuilder(_problem()).with_workers(iterations(100), 2).with_end_to_end_budget().build()


def test_the_budget_start_time_is_stamped_at_solve_start(fake_clock, monkeypatch):
    """Workers receive the parent's solve-start clock, so setup time is charged against the budget."""
    # --- arrange ----------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_workers(seconds(10.0), 2).with_end_to_end_budget().build()
    fake_clock.advance(4.0)  # time between build and solve is not part of the solve
    received = {}

    def record_configs(configs, *args, **kwargs):
        received["configs"] = configs
        return [], []

    monkeypatch.setattr("max_div._core.solver._parallel._solver.run_workers", record_configs)

    # --- act --------------------------
    with pytest.raises(ValueError, match="no results"):  # no worker ran, so there is no winner to return
        solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert [config.e2e_budget.budget_sec for config in received["configs"]] == [10.0, 10.0]
    assert [config.e2e_budget.t_start for config in received["configs"]] == [fake_clock.monotonic()] * 2


def test_a_budget_spent_during_setup_reaches_the_workers_as_spent():
    """Spawning the workers alone outlasts a tiny budget, so every worker skips its optimization."""
    # --- arrange / act ----------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_workers(seconds(0.01), 2).with_end_to_end_budget().build()
    solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(solution.step_durations) == 3  # initialization, initial selection, optimization
    assert solution.step_durations[-1].n_iterations == 0  # the optimization step ran no iterations
    assert len(solution.i_selected) == 8  # the shared test problem's k


def test_custom_worker_groups_default_the_worker_count_too():
    """Omitting `workers` on the custom path uses the same default count as the dynamic path."""
    # --- act --------------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_custom_worker_groups(seconds(10.0)).build()

    # --- assert -----------------------
    assert len(solver._worker_configs) == default_worker_count()


@dataclass(frozen=True)
class _FailingConfig:
    """A picklable stand-in for a SolverConfig whose solver construction raises inside the worker."""

    seed: int = 99

    def build_solver(self, data_matrix_reader) -> None:
        raise RuntimeError("boom: deliberately failing worker")


def test_a_partially_failed_parallel_solve_warns_and_returns():
    """One dead worker yields a warning naming it, and the surviving workers' best result still comes back."""
    # --- arrange ----------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_seed(7).with_workers(_BUDGET, 2).build()
    solver._solver_configs[1] = _FailingConfig()  # sabotage the second worker only

    # --- act --------------------------
    with pytest.warns(ParallelSolvingWarning, match=r"1 of 2 parallel workers failed"):
        solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert solution.winning_worker == 0
    assert len(solution.workers) == 1


@dataclass(frozen=True)
class _StoppingConfig:
    """A picklable stand-in for a SolverConfig that ends the worker's process before the worker can report."""

    is_killed: bool
    seed: int = 99

    def build_solver(self, data_matrix_reader) -> None:
        if self.is_killed:
            os.kill(os.getpid(), signal.SIGKILL)
        else:
            os._exit(1)


@pytest.mark.parametrize(
    "is_killed, expected",
    [
        (
            True,
            "worker(s) 1 (process was killed by the OS (exit code -9) and hence didn't return a result). "
            "The OS may have done this because memory ran out.",
        ),
        (False, "worker(s) 1 (process stopped unexpectedly (exit code 1) and hence didn't return a result)."),
    ],
    ids=["killed", "exited"],
)
def test_a_parallel_solve_warns_when_the_process_of_a_worker_stops(is_killed: bool, expected: str):
    """A worker that stops without a report yields a warning too, and the best result of the others comes back."""
    # --- arrange ----------------------
    solver = ParallelMaxDivSolverBuilder(_problem()).with_seed(7).with_workers(_BUDGET, 2).build()
    solver._solver_configs[1] = _StoppingConfig(is_killed)

    # --- act --------------------------
    with pytest.warns(ParallelSolvingWarning) as caught:
        solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert [str(warning.message) for warning in caught] == [
        f"1 of 2 parallel workers failed and were left out of the result: {expected}"
    ]
    assert [worker.worker_index for worker in solution.workers] == [0]


def test_the_checkpoints_carry_the_best_selection_across_workers_when_asked():
    """With the switch on, each envelope checkpoint holds the selection its worker held, ending in the winner's."""
    # --- arrange ----------------------
    builder = ParallelMaxDivSolverBuilder(_problem()).with_seed(5).with_intermediate_selections()

    # --- act --------------------------
    solution = builder.with_workers(_BUDGET, 2).build().solve()

    # --- assert -----------------------
    checkpoints = solution.score_checkpoints
    assert all(checkpoint.i_selected is not None for checkpoint in checkpoints)
    assert all(checkpoint.i_selected.shape == (8,) for checkpoint in checkpoints if checkpoint.elapsed.n_iterations > 0)
    assert np.array_equal(checkpoints[-1].i_selected, solution.i_selected)
    assert all(checkpoint.i_selected is None for checkpoint in _solve_dynamic(2).score_checkpoints)
