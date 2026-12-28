import warnings

import numpy as np
import pytest

from max_div._core._warnings import SolverBudgetWarning
from max_div._core.benchmark_problems import BenchmarkProblemFactory
from max_div._core.constraints import Constraint
from max_div._core.metrics import (
    DistanceMetric,
    DiversityMetric,
    DiversityObjectiveSimple,
    HybridDiversityMetric,
)
from max_div._core.problem import MaxDivProblem
from max_div._core.solver import (
    ConstraintPenalty,
    MaxDivSolver,
    MaxDivSolverBuilder,
    SolverPreset,
    Verbosity,
    iterations,
    seconds,
)
from max_div._core.solver._duration import Elapsed
from max_div._core.solver._score_checkpoint import ScoreCheckpoint
from max_div._core.solver._solver_step import InitializationStep, OptimizationStep, SolverStepResult
from max_div._core.solver._strategies import InitializationStrategy, OptimizationStrategy
from max_div._core.solver._strategies._initialization._init_farthest_point import InitFarthestPoint
from max_div._core.solver._strategies._initialization._init_given_selection import InitGivenSelection
from max_div._core.solver._strategies._initialization._init_most_feasible import InitMostFeasible
from tests.helpers import swept_benchmark_problems


# ==================================================================================================
#  Fixture
# ==================================================================================================
@pytest.fixture
def dummy_problem() -> MaxDivProblem:
    return MaxDivProblem.new(
        vectors=np.random.rand(10, 5).astype(np.float32),
        k=3,
        diversity_metric=DiversityMetric.geomean_separation(),
    )


# ==================================================================================================
#  MaxDivSolverBuilder - Modifiers
# ==================================================================================================
@pytest.mark.parametrize(
    "strategy, expected_ok",
    [
        (InitializationStrategy.random_selection(), True),
        (OptimizationStrategy.random_swaps(), False),
    ],
)
def test_solver_builder_set_initialization_strategy(dummy_problem, strategy, expected_ok: bool):
    # --- arrange ----------------------
    builder = MaxDivSolverBuilder(dummy_problem)

    # --- act & assert -----------------
    if expected_ok:
        builder = builder.set_initialization_strategy(strategy)
        assert builder is not None
    else:
        with pytest.raises(TypeError):
            _ = builder.set_initialization_strategy(strategy)


@pytest.mark.parametrize(
    "strategies, expected_ok",
    [
        ([OptimizationStrategy.random_swaps(), OptimizationStrategy.random_swaps()], True),
        ([OptimizationStrategy.random_swaps()], True),
        ([InitializationStrategy.random_selection()], False),
        ([InitializationStrategy.random_selection(), OptimizationStrategy.random_swaps()], False),
        ([OptimizationStrategy.random_swaps(), InitializationStrategy.random_selection()], False),
    ],
)
def test_solver_builder_add_solver_steps(dummy_problem, strategies: list, expected_ok: bool):
    # --- arrange ----------------------
    builder = MaxDivSolverBuilder(dummy_problem)
    solver_steps = [
        InitializationStep(s) if isinstance(s, InitializationStrategy) else OptimizationStep(s, duration=seconds(10))
        for s in strategies
    ]

    # --- act & assert -----------------
    if expected_ok:
        builder = builder.add_solver_steps(solver_steps)
        assert builder is not None
    else:
        with pytest.raises(TypeError):
            _ = builder.add_solver_steps(solver_steps)


# ==================================================================================================
#  MaxDivSolverBuilder - Tie-Breaker Metrics
# ==================================================================================================
@pytest.mark.parametrize(
    "diversity_metric, expected_tie_breakers",
    [
        (
            DiversityMetric.min_separation(),
            [DiversityMetric.approx_geomean_separation(), DiversityMetric.non_zero_separation_frac()],
        ),
        (DiversityMetric.geomean_separation(), [DiversityMetric.non_zero_separation_frac()]),
        (DiversityMetric.approx_geomean_separation(), [DiversityMetric.non_zero_separation_frac()]),
        (DiversityMetric.harmonic_mean_separation(), [DiversityMetric.non_zero_separation_frac()]),
        (DiversityMetric.mean_separation(), []),
        (
            DiversityMetric.gpq_separation(0.25),
            [DiversityMetric.approx_geomean_separation(), DiversityMetric.non_zero_separation_frac()],
        ),
    ],
)
def test_max_div_solver_builder_tie_breaker_metrics_defaults(
    diversity_metric: DiversityMetric, expected_tie_breakers: list[DiversityMetric]
):
    # --- arrange ----------------------
    builder = MaxDivSolverBuilder(
        MaxDivProblem.new(
            vectors=np.random.rand(10, 5).astype(np.float32),
            k=3,
            diversity_metric=diversity_metric,
        )
    ).with_default_diversity_tie_breakers()

    # --- act --------------------------
    solver = builder.build()

    # --- assert -----------------------
    assert solver._diversity_objectives[0].diversity_metric == diversity_metric
    primary_spec = solver._diversity_objectives[0].distance_spec
    assert solver._diversity_objectives[1:] == [
        DiversityObjectiveSimple(tb, primary_spec) for tb in expected_tie_breakers
    ]


def test_max_div_solver_builder_tie_breaker_metrics_custom(dummy_problem):
    # --- arrange ----------------------
    builder = MaxDivSolverBuilder(dummy_problem).with_diversity_tie_breakers(
        [
            DiversityMetric.approx_geomean_separation(),
            DiversityMetric.non_zero_separation_frac(),
            DiversityMetric.mean_separation(),
        ]
    )

    # --- act --------------------------
    solver = builder.build()

    # --- assert -----------------------
    main_objective, *tie_breakers = solver._diversity_objectives
    assert main_objective.diversity_metric == DiversityMetric.geomean_separation()
    assert [tb.diversity_metric for tb in tie_breakers] == [
        DiversityMetric.approx_geomean_separation(),
        DiversityMetric.non_zero_separation_frac(),
        DiversityMetric.mean_separation(),
    ]
    assert all(isinstance(tb, DiversityObjectiveSimple) for tb in tie_breakers)


def test_max_div_solver_builder_refuses_custom_tie_breakers_for_a_hybrid_metric():
    # --- arrange ----------------------
    problem = MaxDivProblem.new(
        np.random.default_rng(0).random((20, 3)).astype(np.float32),
        k=4,
        diversity_metric=HybridDiversityMetric.geomean_of(
            DiversityMetric.min_separation(), DiversityMetric.min_separation().over(DistanceMetric.along_axis(0))
        ),
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="not supported for a hybrid"):
        MaxDivSolverBuilder(problem).with_diversity_tie_breakers([DiversityMetric.mean_separation()])


# ==================================================================================================
#  MaxDivSolverBuilder - Data matrices produced in solve(), not build()
# ==================================================================================================
def test_the_data_matrices_are_produced_by_solve_not_by_build(dummy_problem, monkeypatch):
    """build() only assembles the solver; each solve() produces the data matrices, so their cost is part of solve()."""
    # --- arrange ----------------------
    from max_div._core.distance_storage import InProcessDataMatrixReader

    n_readers_created = 0
    real_init = InProcessDataMatrixReader.__init__

    def counting_init(self, producers):
        nonlocal n_readers_created
        n_readers_created += 1
        real_init(self, producers)

    monkeypatch.setattr(InProcessDataMatrixReader, "__init__", counting_init)

    # --- act / assert -----------------
    solver = MaxDivSolverBuilder(dummy_problem).with_preset(iterations(5), SolverPreset.RANDOM).build()
    assert n_readers_created == 0  # build() did not touch the distances

    solver.solve(verbosity=Verbosity.SILENT)
    solver.solve(verbosity=Verbosity.SILENT)
    assert n_readers_created == 2  # the data matrices are produced once per solve


# ==================================================================================================
#  MaxDivSolverBuilder - End-to-End
# ==================================================================================================
def test_max_div_solver_builder_end_to_end():
    # --- arrange ----------------------
    vectors = np.random.rand(10, 5).astype(np.float32)
    k = 5
    init_strategy = InitializationStrategy.random_selection()
    solver_steps = [
        OptimizationStep(OptimizationStrategy.random_swaps(), seconds(1)),
        OptimizationStep(OptimizationStrategy.random_swaps(), iterations(100)),
    ]
    constraints = [
        Constraint(set(range(5)), min_count=2, max_count=3),
        Constraint(set(range(5, 10)), min_count=2, max_count=3),
    ]

    # --- act --------------------------
    builder = (
        MaxDivSolverBuilder(
            MaxDivProblem.new(
                vectors=vectors,
                k=k,
                distance_metric=DistanceMetric.l1_manhattan(),
                diversity_metric=DiversityMetric.min_separation(),
                constraints=constraints,
            )
        )
        .set_initialization_strategy(init_strategy)
        .add_solver_steps(solver_steps)
        .with_seed(123)
    )
    solver = builder.build()

    # --- assert -----------------------
    assert isinstance(solver, MaxDivSolver)
    assert solver._n == vectors.shape[0]
    # the data matrices are produced by solve(), not build(): a full matrix of the expected shape here
    (distance_spec,) = solver._diversity_objectives[0].distinct_distance_specs()
    data_matrix = solver._data_matrix_reader_provider().data_matrix(distance_spec.matrix_id)
    assert data_matrix.array.shape == (vectors.shape[0], vectors.shape[0])  # AUTO -> full matrix at this size
    assert solver._k == k
    assert len(solver._solver_steps) == 3
    assert solver._solver_steps[0].name() == init_strategy.name
    assert solver._solver_steps[1].name() == solver_steps[0].name()
    assert solver._solver_steps[2].name() == solver_steps[1].name()
    assert solver._diversity_objectives[0].diversity_metric == DiversityMetric.min_separation()
    assert solver._constraints == tuple(constraints)
    assert solver._seed == 123


# ==================================================================================================
#  MaxDivSolverBuilder - Constraint penalty
# ==================================================================================================
def test_solver_builder_constraint_penalty_default(dummy_problem):
    # --- act --------------------------
    solver = MaxDivSolverBuilder(dummy_problem).build()

    # --- assert -----------------------
    assert solver._constraint_penalty == ConstraintPenalty.LINEAR


def test_solver_builder_constraint_penalty_quadratic(dummy_problem):
    # --- act --------------------------
    solver = MaxDivSolverBuilder(dummy_problem).with_constraint_penalty(ConstraintPenalty.QUADRATIC).build()

    # --- assert -----------------------
    assert solver._constraint_penalty == ConstraintPenalty.QUADRATIC


def test_max_div_solver_quadratic_penalty_end_to_end():
    # --- arrange ----------------------
    problem = MaxDivProblem.new(
        vectors=np.random.rand(20, 5).astype(np.float32),
        k=5,
        diversity_metric=DiversityMetric.min_separation(),
        constraints=[Constraint(set(range(10)), min_count=2, max_count=3)],
    )
    solver = (
        MaxDivSolverBuilder(problem)
        .with_seed(7)
        .with_preset(iterations(100))
        .with_constraint_penalty(ConstraintPenalty.QUADRATIC)
    ).build()

    # --- act --------------------------
    result = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(result.i_selected) == problem.k
    score_after_initialization = result.score_checkpoints[1].score
    score_after_optimization = result.score_checkpoints[-1].score
    assert score_after_optimization >= score_after_initialization


# ==================================================================================================
#  Presets
# ==================================================================================================
@pytest.mark.parametrize("n", [100, 500])
@pytest.mark.parametrize("problem_name", swept_benchmark_problems())
@pytest.mark.parametrize("preset", list(SolverPreset))
def test_max_div_solver_builder_preset(problem_name: str, n: int, preset: SolverPreset):
    """
    Test different preset strategy on reference problems and check if we're optimizing.
    """

    # --- arrange ----------------------

    # prepare problem & solver state
    problem: MaxDivProblem = BenchmarkProblemFactory.construct_problem(
        name=problem_name,
        n=n,
        diversity_metric=DiversityMetric.approx_geomean_separation(),
    )

    # --- act --------------------------
    solver = (
        MaxDivSolverBuilder(problem)
        .with_seed(42)
        .with_preset(
            target_duration=iterations(100),
            preset=preset,
        )
    ).build()
    result = solver.solve(verbosity=Verbosity.TABULAR_DEBUG)

    # --- assert -----------------------
    score_after_initialization = result.score_checkpoints[1].score
    score_after_optimization = result.score_checkpoints[-1].score

    assert score_after_initialization.size == 1.0, "initialization should select k items."
    assert score_after_optimization.size == 1.0, "final solution should contain k items."
    assert len(result.i_selected) == problem.k, "final solution should contain k items."

    assert score_after_optimization > score_after_initialization, "Optimization should improve the score."


@pytest.mark.parametrize("preset", [SolverPreset.SMART, SolverPreset.THOROUGH])
@pytest.mark.parametrize(
    "constraints,expected_init",
    [
        ([], InitFarthestPoint),
        ([Constraint(set(range(10)), min_count=2, max_count=3)], InitMostFeasible),
    ],
)
def test_with_preset_switches_init_on_constraints(
    preset: SolverPreset, constraints: list[Constraint], expected_init: type[InitializationStrategy]
):
    """with_preset gives SMART/THOROUGH the feasibility-witness init when the problem is constrained."""
    # --- arrange ----------------------
    problem = MaxDivProblem.new(
        vectors=np.random.rand(20, 5).astype(np.float32),
        k=5,
        diversity_metric=DiversityMetric.min_separation(),
        constraints=constraints,
    )

    # --- act --------------------------
    builder = MaxDivSolverBuilder(problem).with_preset(iterations(100), preset)

    # --- assert -----------------------
    assert isinstance(builder._solver_steps[0]._strategy, expected_init)


# ==================================================================================================
#  MaxDivSolverBuilder - initial selection
# ==================================================================================================
_INITIAL_SELECTION = [9, 4, 0]


@pytest.mark.parametrize(
    "configure_builder",
    [
        lambda builder: builder.with_initial_selection(_INITIAL_SELECTION).with_preset(iterations(20)),
        lambda builder: builder.with_preset(iterations(20)).with_initial_selection(_INITIAL_SELECTION),
        lambda builder: (
            builder.set_initialization_strategy(InitializationStrategy.farthest_point())
            .with_preset(iterations(20))
            .with_initial_selection(_INITIAL_SELECTION)
        ),
    ],
    ids=["before-preset", "after-preset", "after-a-preset-replaced-the-user-init"],
)
def test_the_initial_selection_replaces_the_preset_initialization_in_any_call_order(dummy_problem, configure_builder):
    """with_preset rewrites the steps, yet the initial selection is the first step whichever call came first."""
    # --- act --------------------------
    _, config = configure_builder(MaxDivSolverBuilder(dummy_problem)).prepare_storage_and_config()

    # --- assert -----------------------
    assert isinstance(config.solver_steps[0]._strategy, InitGivenSelection)


@pytest.mark.parametrize("is_selection_first", [True, False])
def test_an_initial_selection_and_an_explicit_initialization_strategy_conflict(dummy_problem, is_selection_first):
    """Giving the solve 2 starting points is rejected at build time, whichever was given first."""
    # --- arrange ----------------------
    builder = MaxDivSolverBuilder(dummy_problem)
    calls = [
        lambda: builder.with_initial_selection(_INITIAL_SELECTION),
        lambda: builder.set_initialization_strategy(InitializationStrategy.farthest_point()),
    ]
    for call in calls if is_selection_first else reversed(calls):
        call()

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="conflicts with an explicitly set initialization strategy"):
        builder.build()


def test_a_solve_starts_from_the_initial_selection(dummy_problem):
    """The selection after initialization is exactly the initial selection."""
    # --- arrange ----------------------
    builder = (
        MaxDivSolverBuilder(dummy_problem)
        .with_preset(iterations(20))
        .with_initial_selection(_INITIAL_SELECTION)
        .with_intermediate_selections()
    )

    # --- act --------------------------
    solution = builder.build().solve()

    # --- assert -----------------------
    (init_checkpoint,) = [
        checkpoint
        for checkpoint in solution.score_checkpoints
        if checkpoint.step_identity.step_name == "InitGivenSelection()"
    ]
    assert sorted(init_checkpoint.i_selected.tolist()) == sorted(_INITIAL_SELECTION)


# ==================================================================================================
#  MaxDivSolverBuilder - end-to-end budget
# ==================================================================================================
def test_an_end_to_end_budget_requires_a_time_budget(dummy_problem):
    """An iteration count cannot bound the store build and initialization, so build() rejects the aggregation."""
    # --- arrange / act / assert -------
    with pytest.raises(ValueError, match="requires a time budget"):
        MaxDivSolverBuilder(dummy_problem).with_preset(iterations(100)).with_end_to_end_budget().build()


def test_a_budget_spent_during_setup_skips_the_optimization(dummy_problem, fake_clock):
    """With the budget gone before optimization starts, the solve warns and returns the initialization's selection."""
    # --- arrange ----------------------
    solver = (
        MaxDivSolverBuilder(dummy_problem)
        .with_preset(seconds(10.0), SolverPreset.RANDOM)
        .with_end_to_end_budget()
        .build()
    )
    reader_provider = solver._data_matrix_reader_provider
    solver._data_matrix_reader_provider = lambda: (fake_clock.advance(11.0), reader_provider())[
        1
    ]  # producing the data matrices spends the whole budget

    # --- act --------------------------
    with pytest.warns(SolverBudgetWarning, match="spent before optimization started"):
        solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(solution.step_durations) == 3  # initialization, initial selection, optimization
    assert solution.step_durations[-1].n_iterations == 0  # the optimization step ran no iterations
    assert len(solution.i_selected) == dummy_problem.k


def test_solve_hands_every_step_the_budget_and_its_start(dummy_problem, fake_clock, monkeypatch):
    """Each solve pushes the budget and the solve-start time into the steps, like the seeds."""
    # --- arrange ----------------------
    solver = (
        MaxDivSolverBuilder(dummy_problem)
        .with_preset(seconds(10.0), SolverPreset.RANDOM)
        .with_end_to_end_budget()
        .build()
    )
    fake_clock.advance(4.0)  # time before solve is not part of the budget
    received = []
    original = OptimizationStep.set_e2e_budget

    def record_budget(self, e2e_budget):
        received.append((e2e_budget.budget_sec, e2e_budget.t_start))
        original(self, e2e_budget)

    monkeypatch.setattr(OptimizationStep, "set_e2e_budget", record_budget)
    # stub the run: under a frozen fake clock a real time-budgeted run would never finish
    monkeypatch.setattr(
        OptimizationStep,
        "run",
        lambda self, state, step_identity, *args, **kwargs: SolverStepResult(
            score_checkpoints=[ScoreCheckpoint(step_identity, Elapsed(t_elapsed_sec=0.0, n_iterations=0), state.score)]
        ),
    )

    # --- act --------------------------
    solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert received == [(10.0, fake_clock.monotonic())]


@pytest.mark.parametrize("duration", [seconds(0.05), iterations(5)])
def test_a_step_budget_never_warns_about_a_spent_budget(dummy_problem, duration):
    """Only an end-to-end budget can arrive spent; the warning must not fire without the flag."""
    # --- arrange ----------------------
    solver = MaxDivSolverBuilder(dummy_problem).with_preset(duration, SolverPreset.RANDOM).build()

    # --- act --------------------------
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert [w for w in caught if issubclass(w.category, SolverBudgetWarning)] == []
