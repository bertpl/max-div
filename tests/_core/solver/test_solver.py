import gc
import time
import weakref

import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core._utils import stdout_to_file
from max_div._core.constraints import Constraint
from max_div._core.distance_storage import DistanceStorageType
from max_div._core.metrics import DistanceMetric, DiversityMetric, HybridAggregationBase, HybridDiversityMetric
from max_div._core.numba_precompile import numba_precompile
from max_div._core.problem import MaxDivProblem
from max_div._core.solver import MaxDivSolution, MaxDivSolverBuilder, Verbosity
from max_div._core.solver._builders import ParallelMaxDivSolverBuilder
from max_div._core.solver._duration import iterations
from max_div._core.solver._parallel import ParallelMaxDivSolution
from max_div._core.solver._presets import SolverPreset
from max_div._core.solver._score_checkpoint import ScoreCheckpoint
from max_div._core.solver._solver_state import SolverState
from max_div._core.solver._solver_step import OptimizationStep, SolverStep
from max_div._core.solver._step_identity import SolverStepIdentity
from max_div._core.solver._strategies import InitializationStrategy, OptimizationStrategy
from tests._core.metrics._distance.helpers import (
    condensed_distances,
    custom_l1,
    custom_minkowski,
    l2_and_projections_reference,
)


# ==================================================================================================
#  Helpers
# ==================================================================================================
def assert_score_checkpoints_are_sane(score_checkpoints: list[ScoreCheckpoint]):
    # --- non-empty ------------------------------
    assert len(score_checkpoints) >= 1, "score_checkpoints must contain at least one entry"

    # --- check step names -----------------------
    singular_step_names = []
    for step_name in (checkpoint.step_identity.step_name for checkpoint in score_checkpoints):
        if (len(singular_step_names) == 0) or (step_name != singular_step_names[-1]):
            # only deduplicate consecutive identical step names
            singular_step_names.append(step_name)

    assert len(set(singular_step_names)) == len(singular_step_names), (
        "score_checkpoints contains duplicate non-consecutive step names"
    )

    # the first step is the solver state initialization; the others are the actual solver steps
    assert singular_step_names[0] == "Init SolverState"

    # --- check iteration counts -----------------
    iter_values = [checkpoint.elapsed.n_iterations for checkpoint in score_checkpoints]
    assert min(iter_values) >= 0, "score_checkpoints contains negative iteration counts"
    assert len(iter_values) == len(set(iter_values)), "score_checkpoints contains duplicate iteration counts"
    assert iter_values == sorted(iter_values), "score_checkpoints iteration counts should be strictly increasing"

    # --- check elapsed times --------------------
    t_values = [checkpoint.elapsed.t_elapsed_sec for checkpoint in score_checkpoints]
    assert min(t_values) >= 0.0, "score_checkpoints contains negative elapsed times"
    # NOTE: duplicate time values can happen if iterations are very fast, so we don't assert uniqueness here
    assert t_values == sorted(t_values), "score_checkpoints elapsed times should be non-decreasing"


# ==================================================================================================
#  Tests
# ==================================================================================================
def test_solver_minimal(example_solver):
    # --- act --------------------------
    solution = example_solver.solve()

    # --- assert -----------------------
    assert isinstance(solution, MaxDivSolution)
    assert_score_checkpoints_are_sane(solution.score_checkpoints)
    assert solution.duration.n_iterations == sum(solution.step_durations).n_iterations
    assert solution.duration.t_elapsed_sec >= sum(solution.step_durations).t_elapsed_sec
    assert solution.duration == solution.score_checkpoints[-1].elapsed
    assert solution.score == solution.score_checkpoints[-1].score


def test_solver_solution_constraint_counts(example_solver):
    # --- act --------------------------
    solution = example_solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert solution.n_constraints == 2
    assert solution.n_constraints_satisfied == 2


@pytest.mark.parametrize(
    "verbosity,error_expected",
    [
        (0, False),
        (10, False),
        (20, False),
        (21, False),
        (22, False),
        (23, False),
        (24, True),
        (25, False),
        (26, True),
        (42, True),
    ],
)
def test_solver_verbosity(example_solver, tmp_path, verbosity: int, error_expected: bool):
    # --- act & assert -----------------
    if not error_expected:
        # arrange
        output_file = tmp_path / "output.txt"

        # act
        with stdout_to_file(filename=output_file):
            _ = example_solver.solve(verbosity=verbosity)

        # assert
        output_content = output_file.read_text()
        if verbosity == 0:
            assert len(output_content) == 0, f"Expected no output for verbosity=0, but got: {output_content}"
        else:
            assert output_content != "", f"Expected output for verbosity={verbosity}, but file is empty"

    else:
        # act & assert
        with pytest.raises(ValueError):
            _ = example_solver.solve(verbosity=verbosity)


@pytest.mark.parametrize("form", ["condensed", "square"])
def test_solver_vector_and_distance_input_bit_identical(form: str):
    """Solving via from_distances with the vector flavor's own distances gives bit-identical solutions.

    Square input is adopted as the full matrix and condensed input is expanded into one, so this
    exercises both distance-input paths.
    """

    # --- arrange ----------------------
    rng = np.random.default_rng(20260713)
    vectors = rng.random((40, 4)).astype(np.float32)
    kwargs: dict = {"k": 8, "diversity_metric": DiversityMetric.geomean_separation()}
    problem_vec = MaxDivProblem.new(vectors, distance_metric=DistanceMetric.l2_euclidean(), **kwargs)
    condensed = condensed_distances(vectors, DistanceMetric.l2_euclidean())
    distances = np.ascontiguousarray(squareform(condensed)) if form == "square" else condensed
    problem_dist = MaxDivProblem.from_distances(distances, **kwargs)

    # --- act --------------------------
    solutions = [
        MaxDivSolverBuilder(problem).with_preset(iterations(500)).with_seed(7).build().solve(verbosity=Verbosity.SILENT)
        for problem in (problem_vec, problem_dist)
    ]

    # --- assert -----------------------
    assert list(solutions[0].i_selected) == list(solutions[1].i_selected)
    assert solutions[0].score == solutions[1].score


def test_solver_deterministic_above_candidate_cap():
    """Same seed → identical selections on a problem large enough that swap candidates are subsampled."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260802)
    vectors = rng.random((600, 3)).astype(np.float32)  # pool of ~590 non-selected items exceeds the initial cap
    problem = MaxDivProblem.new(vectors, k=10, diversity_metric=DiversityMetric.geomean_separation())

    # --- act --------------------------
    solution_1 = (
        MaxDivSolverBuilder(problem).with_preset(iterations(100)).with_seed(7).build().solve(verbosity=Verbosity.SILENT)
    )
    solution_2 = (
        MaxDivSolverBuilder(problem).with_preset(iterations(100)).with_seed(7).build().solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    assert list(solution_1.i_selected) == list(solution_2.i_selected)


def test_solver_repeated_solve_reproduces_the_first():
    """A second solve() on the same SMART solver selects what the first did; adaptive learning must not leak."""
    # --- arrange ----------------------
    rng = np.random.default_rng(20260822)
    vectors = rng.random((80, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=8)
    solver = MaxDivSolverBuilder(problem).with_preset(iterations(200), SolverPreset.SMART).with_seed(7).build()

    # --- act --------------------------
    first = solver.solve(verbosity=Verbosity.SILENT)
    second = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert list(first.i_selected) == list(second.i_selected)
    assert first.score == second.score


@pytest.mark.parametrize(
    "distance_metric",
    [DistanceMetric.l2_euclidean(), DistanceMetric.cosine(), DistanceMetric.custom(custom_l1)],
    ids=repr,
)
def test_solver_lazy_backend_bit_identical_selection(distance_metric: DistanceMetric):
    """A solve on the lazy backend selects exactly what the full-matrix solve selects."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260731)
    vectors = rng.random((40, 4)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors, k=8, distance_metric=distance_metric, diversity_metric=DiversityMetric.geomean_separation()
    )
    solver_full_matrix = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(500))
        .with_seed(7)
        .with_distance_storage(DistanceStorageType.FULL_MATRIX)
        .build()
    )
    solver_lazy = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(500))
        .with_seed(7)
        .with_distance_storage(DistanceStorageType.LAZY)
        .build()
    )

    # --- act --------------------------
    solution_full_matrix = solver_full_matrix.solve(verbosity=Verbosity.SILENT)
    solution_lazy = solver_lazy.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert list(solution_lazy.i_selected) == list(solution_full_matrix.i_selected)
    assert solution_lazy.score == solution_full_matrix.score


# ==================================================================================================
#  MEAN_PAIRWISE_DISTANCE metric
# ==================================================================================================
def _mean_pairwise_distance_of(vectors: np.ndarray, indices: np.ndarray) -> float:
    """Brute-force mean pairwise L2 distance among the vectors at 'indices'."""
    selected = vectors[indices].astype(np.float64)
    dists = [
        float(np.linalg.norm(selected[i] - selected[j]))
        for i in range(len(selected))
        for j in range(i + 1, len(selected))
    ]
    return float(np.mean(dists))


def _make_mean_pairwise_distance_problem(n: int = 60, k: int = 8) -> tuple[MaxDivProblem, np.ndarray]:
    rng = np.random.default_rng(seed=20260713)
    vectors = rng.random((n, 3)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors=vectors,
        k=k,
        distance_metric=DistanceMetric.l2_euclidean(),
        diversity_metric=DiversityMetric.mean_pairwise_distance(),
    )
    return problem, vectors


def test_solver_mean_pairwise_distance_end_to_end():
    # --- arrange ----------------------
    problem, vectors = _make_mean_pairwise_distance_problem()
    solver = MaxDivSolverBuilder(problem).with_preset(iterations(300)).with_seed(42).build()

    # --- act --------------------------
    solution = solver.solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(solution.i_selected) == problem.k
    assert len(set(solution.i_selected)) == problem.k
    # reported diversity equals brute-force mean pairwise distance of the returned selection
    expected = _mean_pairwise_distance_of(vectors, solution.i_selected)
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


def test_solver_mean_pairwise_distance_deterministic():
    # --- arrange ----------------------
    problem, _ = _make_mean_pairwise_distance_problem()

    # --- act --------------------------
    solutions = [
        MaxDivSolverBuilder(problem).with_preset(iterations(300)).with_seed(7).build().solve(verbosity=Verbosity.SILENT)
        for _ in range(2)
    ]

    # --- assert -----------------------
    assert np.array_equal(solutions[0].i_selected, solutions[1].i_selected)
    assert solutions[0].score == solutions[1].score


def _greedy_max_sum_selection(vectors: np.ndarray, k: int) -> np.ndarray:
    """Classical greedy insertion for max-sum diversity (1/2-approximation baseline)."""
    v = vectors.astype(np.float64)
    d = np.sqrt(((v[:, None, :] - v[None, :, :]) ** 2).sum(axis=2))
    selection = list(np.unravel_index(np.argmax(d), d.shape))  # start from the farthest pair
    while len(selection) < k:
        sums = d[:, selection].sum(axis=1)
        sums[selection] = -np.inf  # already selected
        selection.append(int(np.argmax(sums)))
    return np.array(selection, dtype=np.int32)


def test_solver_mean_pairwise_distance_meets_greedy_baseline():
    """The solver must meet or beat the classical greedy max-sum baseline on a modest budget."""

    # --- arrange ----------------------
    problem, vectors = _make_mean_pairwise_distance_problem()
    greedy_score = _mean_pairwise_distance_of(vectors, _greedy_max_sum_selection(vectors, problem.k))

    # --- act --------------------------
    solution = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(1500))
        .with_seed(3)
        .build()
        .solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    assert solution.score.diversity >= greedy_score * (1.0 - 1e-6)


@pytest.mark.parametrize("preset", [SolverPreset.RANDOM, SolverPreset.GUIDED, SolverPreset.SMART])
@pytest.mark.parametrize("constrained", [False, True], ids=["unconstrained", "constrained"])
def test_solver_k_equals_n_returns_the_forced_full_selection(preset: SolverPreset, constrained: bool):
    """k == n adopts every item and skips the solver steps, whatever the preset and constraints."""
    # --- arrange ----------------------
    n = 20
    vectors = np.random.default_rng(0).random((n, 3)).astype(np.float32)
    constraints = [Constraint(int_set=set(range(8)), min_count=2, max_count=4)] if constrained else None
    problem = MaxDivProblem.new(vectors, k=n, constraints=constraints)

    # --- act --------------------------
    solution = MaxDivSolverBuilder(problem).with_preset(iterations(50), preset=preset).build().solve(verbosity=0)

    # --- assert -----------------------
    assert np.array_equal(np.sort(solution.i_selected), np.arange(n, dtype=np.int32))
    assert solution.score.size == 1.0
    assert solution.score.diversity > 0.0


@pytest.mark.parametrize("k", [2, 19, 20])
def test_solver_selection_is_valid_at_every_k_boundary(k: int):
    """Selections at the k boundaries (2, n-1, n) are in range, duplicate-free, and of size k."""
    # --- arrange ----------------------
    n = 20
    vectors = np.random.default_rng(1).random((n, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=k)

    # --- act --------------------------
    solution = MaxDivSolverBuilder(problem).with_preset(iterations(50)).build().solve(verbosity=0)

    # --- assert -----------------------
    selected = solution.i_selected
    assert selected.shape[0] == k
    assert len(set(selected.tolist())) == k
    assert selected.min() >= 0
    assert selected.max() < n


# ==================================================================================================
#  Savepoint release
# ==================================================================================================
def test_solver_solves_a_constrained_problem_with_extremely_small_distances():
    """Distances so small that every sampling probability becomes NaN still give a full, feasible selection."""
    # --- arrange ----------------------
    vectors = (np.random.default_rng(1).random((640, 3)) * 1e-19).astype(np.float32)
    constraint = Constraint(int_set={0, 1, 2, 3, 4}, min_count=1, max_count=3)
    problem = MaxDivProblem.new(
        vectors,
        k=20,
        distance_metric=DistanceMetric.l2s_euclidean_squared(),
        diversity_metric=DiversityMetric.geomean_separation(),
        constraints=[constraint],
    )

    # --- act --------------------------
    solution = MaxDivSolverBuilder(problem).with_preset(iterations(20)).build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    selected = set(solution.i_selected.tolist())
    assert len(selected) == 20
    assert 1 <= len(selected & constraint.int_set) <= 3


def test_a_solve_frees_its_state_without_the_cyclic_collector(monkeypatch: pytest.MonkeyPatch):
    """A finished solve leaves no state behind, without the cyclic garbage collector.

    The state and the scope objects it hands out refer to each other, so reference counting never
    reclaims them.  Python's cyclic garbage collector would, but it is triggered by the number of
    container objects allocated, not by their total size, so a state holding a distance matrix is
    not collected before the process runs out of memory.  Without the release after each step,
    several solves on large problems in one process exhaust memory.
    """
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((200, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=10)

    # A solve during which numba compiles creates a reference cycle through numba's objects: an
    # error from numba's type inference holds a traceback, and the traceback's frames refer to the
    # solver's frames, which hold the state.
    #
    # With every function compiled before the measurement, only the solver's own cycles can keep the
    # state of the measured solve alive.
    numba_precompile()

    seen: list[weakref.ref] = []
    original_new = SolverState.new.__func__

    def recording_new(cls, **kwargs) -> SolverState:
        """Build the state as usual, keeping a weak reference so its lifetime can be observed."""
        state = original_new(cls, **kwargs)
        seen.append(weakref.ref(state))
        return state

    monkeypatch.setattr(SolverState, "new", classmethod(recording_new))

    # --- act --------------------------
    gc.collect()
    gc.disable()
    try:
        solution = (
            MaxDivSolverBuilder(problem)
            .set_initialization_strategy(InitializationStrategy.random_selection())
            .add_solver_step(OptimizationStep(OptimizationStrategy.random_swaps(), iterations(20)))
            .build()
            .solve(verbosity=Verbosity.SILENT)
        )
        # drop the solution before checking which states are still alive, as a caller that discards it would
        del solution
        still_alive = [ref for ref in seen if ref() is not None]
    finally:
        gc.enable()

    # --- assert -----------------------
    assert seen, "the solve should have built a state"
    assert still_alive == []


# ==================================================================================================
#  Hybrid diversity metric
# ==================================================================================================
def _min_pairwise(values: np.ndarray) -> float:
    """Brute-force smallest pairwise Euclidean distance among the rows of `values` (float64)."""
    rows = values.astype(np.float64)
    return float(min(np.linalg.norm(rows[i] - rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))))


def _min_separations(vectors: np.ndarray, indices: np.ndarray, axis: int) -> tuple[float, float]:
    """Return the selection's min L2 separation and its min separation along `axis`."""
    selected = vectors[indices]
    return _min_pairwise(selected), _min_pairwise(selected[:, [axis]])


def _expected_geomean(vectors: np.ndarray, indices: np.ndarray, axis: int) -> float:
    """Return the geometric mean of the selection's two min separations."""
    min_l2, min_axis = _min_separations(vectors, indices, axis)
    return float(np.sqrt(min_l2 * min_axis))


def _expected_mean(vectors: np.ndarray, indices: np.ndarray, axis: int) -> float:
    """Return the arithmetic mean of the selection's two min separations."""
    min_l2, min_axis = _min_separations(vectors, indices, axis)
    return (min_l2 + min_axis) / 2


def _expected_min(vectors: np.ndarray, indices: np.ndarray, axis: int) -> float:
    """Return the smaller of the selection's 2 min separations."""
    return min(_min_separations(vectors, indices, axis))


_HYBRID_CASES = [
    (HybridDiversityMetric.geomean_of, _expected_geomean),
    (HybridDiversityMetric.mean_of, _expected_mean),
    (HybridDiversityMetric.min_of, _expected_min),
]


def test_hybrid_cases_cover_every_aggregation_factory() -> None:
    """`_HYBRID_CASES` holds one case per `HybridAggregationBase` subclass's public factory."""
    # --- arrange / act ----------------
    factory_names = {factory.__name__ for factory, _ in _HYBRID_CASES}

    # --- assert -----------------------
    assert factory_names == {
        f"{aggregation_type.name}_of" for aggregation_type in HybridAggregationBase.__subclasses__()
    }


def _hybrid_problem(factory) -> tuple[MaxDivProblem, np.ndarray]:
    """Return a small vector problem over a two-term hybrid (min separation over L2 and along axis 0) and its vectors.

    Random coordinates keep every axis separation non-zero.
    """
    vectors = np.random.default_rng(20260913).random((50, 3)).astype(np.float32)
    hybrid = factory(
        DiversityMetric.min_separation(), DiversityMetric.min_separation().over(DistanceMetric.along_axis(0))
    )
    return MaxDivProblem.new(vectors, k=8, diversity_metric=hybrid), vectors


@pytest.mark.parametrize("factory, expected_score", _HYBRID_CASES)
def test_solver_hybrid_metric_solves_and_scores_end_to_end(factory, expected_score):
    """A hybrid solves to a valid selection and reports the aggregation of its terms' separations."""
    # --- arrange ----------------------
    problem, vectors = _hybrid_problem(factory)
    builder = MaxDivSolverBuilder(problem).with_preset(iterations(400)).with_seed(11)

    # --- act --------------------------
    solution = builder.build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(solution.i_selected) == problem.k
    assert len(set(solution.i_selected.tolist())) == problem.k
    expected = expected_score(vectors, solution.i_selected, axis=0)
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


def test_solver_hybrid_metric_is_deterministic():
    """A hybrid solve repeated from one seed selects the same items and scores the same."""
    # --- arrange ----------------------
    problem, _ = _hybrid_problem(HybridDiversityMetric.geomean_of)

    # --- act --------------------------
    solutions = [
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(400))
        .with_seed(11)
        .build()
        .solve(verbosity=Verbosity.SILENT)
        for _ in range(2)
    ]

    # --- assert -----------------------
    assert list(solutions[0].i_selected) == list(solutions[1].i_selected)
    assert solutions[0].score == solutions[1].score


@pytest.mark.parametrize("factory, expected_score", _HYBRID_CASES)
def test_solver_hybrid_metric_solves_in_parallel(factory, expected_score):
    """A hybrid solves across worker processes, exercising the shared-memory stores and the tracker fan-out."""
    # --- arrange ----------------------
    problem, vectors = _hybrid_problem(factory)
    builder = ParallelMaxDivSolverBuilder(problem).with_seed(3)

    # --- act --------------------------
    solution = builder.with_workers(iterations(300), 2).build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    assert len(solution.i_selected) == problem.k
    expected = expected_score(vectors, solution.i_selected, axis=0)
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


def _smallest_l2_and_projections_pair_distance(vectors: np.ndarray, i_selected: np.ndarray, k: int | None) -> float:
    """Return the smallest L2-and-projections distance at L2 scale 1 between 2 selected vectors.

    A `k` of None gives the form without `k`.
    """
    selected = vectors[i_selected].astype(np.float64)
    return min(
        l2_and_projections_reference(a, b, l2_scale=1.0, k=k)
        for index, a in enumerate(selected)
        for b in selected[index + 1 :]
    )


@pytest.mark.parametrize("k", [None, 10])
def test_min_separation_over_l2_and_projections_is_the_smallest_pair_distance_of_the_selection(k: int | None):
    """A min-separation solve over L2-and-projections, with or without `k`, scores the closest selected pair."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(20260928).random((60, 2)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors,
        k=10,
        distance_metric=DistanceMetric.l2_and_projections(k=k),
        diversity_metric=DiversityMetric.min_separation(),
    )

    # --- act --------------------------
    solution = (
        MaxDivSolverBuilder(problem).with_preset(iterations(300)).with_seed(5).build().solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    expected = _smallest_l2_and_projections_pair_distance(vectors, solution.i_selected, k)
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


def test_min_separation_over_l2_and_projections_with_k_solves_in_parallel_from_lazy_distance_stores():
    """A 2-worker solve from lazy distance stores over `l2_and_projections(k=...)` scores the closest selected pair.

    A lazy distance store passes the factor on the L2 distance to the compiled pairwise distance function itself;
    a full distance matrix does not.
    """
    # --- arrange ----------------------
    k = 10
    vectors = np.random.default_rng(20260928).random((60, 2)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors,
        k=k,
        distance_metric=DistanceMetric.l2_and_projections(k=k),
        diversity_metric=DiversityMetric.min_separation(),
    )
    builder = ParallelMaxDivSolverBuilder(problem).with_seed(3).with_distance_storage(DistanceStorageType.LAZY)

    # --- act --------------------------
    solution = builder.with_workers(iterations(300), 2).build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    expected = _smallest_l2_and_projections_pair_distance(vectors, solution.i_selected, k)
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


# ==================================================================================================
#  Custom distance metric
# ==================================================================================================
@pytest.mark.parametrize(
    "custom_metric, built_in_metric",
    [
        (DistanceMetric.custom(custom_l1), DistanceMetric.l1_manhattan()),
        (DistanceMetric.custom(custom_minkowski, params=(3.0, True)), DistanceMetric.minkowski(3.0)),
        (DistanceMetric.custom(custom_minkowski, params=(1.5, False)), DistanceMetric.minkowski(1.5, root=False)),
    ],
    ids=repr,
)
@pytest.mark.parametrize("storage_type", [DistanceStorageType.LAZY, DistanceStorageType.FULL_MATRIX], ids=str)
def test_a_custom_distance_selects_what_the_built_in_metric_with_its_formula_selects(
    storage_type, custom_metric, built_in_metric
):
    """A custom metric that computes a built-in metric's floats makes the solve select what the built-in one selects."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(20261014).random((60, 3)).astype(np.float32)

    def solve(distance_metric: DistanceMetric) -> MaxDivSolution:
        problem = MaxDivProblem.new(vectors, k=8, distance_metric=distance_metric)
        builder = MaxDivSolverBuilder(problem).with_preset(iterations(300)).with_seed(11)
        return builder.with_distance_storage(storage_type).build().solve(verbosity=Verbosity.SILENT)

    # --- act --------------------------
    built_in_solution = solve(built_in_metric)
    custom_solution = solve(custom_metric)

    # --- assert -----------------------
    assert list(custom_solution.i_selected) == list(built_in_solution.i_selected)
    assert custom_solution.score.diversity == built_in_solution.score.diversity


@pytest.mark.parametrize(
    "custom_metric, distance_function",
    [
        (DistanceMetric.custom(custom_l1), custom_l1),
        (
            DistanceMetric.custom(custom_minkowski, params=(3.0, True)),
            lambda a, b: custom_minkowski(a, b, 3.0, True),
        ),
    ],
    ids=["no values", "2 values"],
)
def test_a_custom_distance_solves_in_parallel_from_lazy_distance_stores(custom_metric, distance_function):
    """A 2-worker solve over a custom metric scores the selection by the custom function's distances."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(20261014).random((60, 2)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors,
        k=10,
        distance_metric=custom_metric,
        diversity_metric=DiversityMetric.min_separation(),
    )
    builder = ParallelMaxDivSolverBuilder(problem).with_seed(3).with_distance_storage(DistanceStorageType.LAZY)

    # --- act --------------------------
    solution = builder.with_workers(iterations(300), 2).build().solve(verbosity=Verbosity.SILENT)

    # --- assert -----------------------
    selected = vectors[np.asarray(solution.i_selected)]
    expected = min(
        np.float32(distance_function(selected[a], selected[b]))
        for a in range(len(selected))
        for b in range(a + 1, len(selected))
    )
    assert solution.score.diversity == pytest.approx(expected, rel=1e-5)


def test_time_between_steps_counts_on_the_solve_wide_axis(example_solver, monkeypatch):
    """Time spent between steps, outside every step timer, is included in the solution's duration."""
    # --- arrange ----------------------
    delay_sec = 0.05
    original_set_seed = SolverStep.set_seed

    def _slow_set_seed(step, seed):
        time.sleep(delay_sec)  # the solver sets each step's seed between steps, outside every step timer
        original_set_seed(step, seed)

    monkeypatch.setattr(SolverStep, "set_seed", _slow_set_seed)

    # --- act --------------------------
    solution = example_solver.solve()

    # --- assert -----------------------
    n_delays = len(example_solver._solver_steps)
    summed_step_time_sec = sum(solution.step_durations).t_elapsed_sec
    assert solution.duration.t_elapsed_sec >= summed_step_time_sec + n_delays * delay_sec


def test_step_durations_are_listed_in_step_order(example_solver):
    """One duration per step, the solver state initialization first, and the checkpoints name the same steps."""
    # --- arrange / act ----------------
    solution = example_solver.solve()

    # --- assert -----------------------
    assert len(solution.step_durations) == len(example_solver._solver_steps) + 1
    assert solution.step_durations[0].n_iterations == 0  # the initialization runs no iterations
    assert solution.score_checkpoints[0].step_identity == SolverStepIdentity(0, "Init SolverState")
    assert solution.score_checkpoints[-1].step_identity.step_name == example_solver._solver_steps[-1].name()


def test_a_single_solve_leaves_its_checkpoints_untagged(example_solver):
    """Without a coordinator both tags stay None, as no worker can be credited; the checkpoints stay in step order."""
    # --- arrange / act ----------------
    solution = example_solver.solve()

    # --- assert -----------------------
    assert all(checkpoint.worker_index is None for checkpoint in solution.score_checkpoints)
    assert all(checkpoint.group_index is None for checkpoint in solution.score_checkpoints)
    assert [checkpoint.step_identity.step_index for checkpoint in solution.score_checkpoints] == sorted(
        checkpoint.step_identity.step_index for checkpoint in solution.score_checkpoints
    )


@pytest.mark.parametrize("records_selections", [False, True])
def test_checkpoints_carry_the_selection_only_when_asked(records_selections: bool):
    """With the switch on, every checkpoint holds the ascending selection of that moment, the last one the solution's.

    The selections must differ along the trajectory: a checkpoint holding a reference to the state's
    array instead of a copy would make every checkpoint show the final selection.
    """
    # --- arrange ----------------------
    vectors = np.random.default_rng(7).random((30, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=6)
    solver = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(200), SolverPreset.RANDOM)
        .with_intermediate_selections(records_selections)
        .build()
    )

    # --- act --------------------------
    solution = solver.solve()

    # --- assert -----------------------
    selections = [checkpoint.i_selected for checkpoint in solution.score_checkpoints]
    if records_selections:
        assert selections[0].shape == (0,)  # the solver state starts empty
        assert all(selection.shape == (6,) for selection in selections[1:])
        assert all(np.all(np.diff(selection) > 0) for selection in selections)
        assert np.array_equal(selections[-1], solution.i_selected)
        assert len({selection.tobytes() for selection in selections}) > 1
    else:
        assert all(selection is None for selection in selections)


def test_a_solution_records_the_labels_of_its_diversity_objectives():
    """The solution names the primary objective first, then the builder's tie-breakers."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((60, 2)).astype(np.float32)
    problem = MaxDivProblem.new(vectors=vectors, k=6, diversity_metric=DiversityMetric.min_separation())

    # --- act --------------------------
    solution = (
        MaxDivSolverBuilder(problem).with_preset(iterations(50)).with_seed(7).build().solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    assert solution.diversity_objective_labels[0] == "MIN_SEPARATION over L2"
    assert len(solution.diversity_objective_labels) == len(solution.score.diversities) > 1


# ==================================================================================================
#  16-bit distance matrices
# ==================================================================================================
@pytest.mark.parametrize(
    "diversity_metric",
    [
        DiversityMetric.geomean_separation(),
        DiversityMetric.mean_pairwise_distance(),
        HybridDiversityMetric.mean_of(DiversityMetric.mean_separation(), DiversityMetric.mean_pairwise_distance()),
    ],
    ids=["separation", "mean-distance", "hybrid"],
)
def test_a_solve_over_16_bit_distances_selects_the_same_items_when_the_format_holds_them_exactly(
    diversity_metric: DiversityMetric | HybridDiversityMetric,
):
    """A seeded solve makes the same choices from a 16-bit distance matrix as from a 32-bit one with equal distances."""
    # --- arrange ----------------------
    # L1 distances between whole numbers up to 1,000 in 3 dimensions stay below 4,096, which 12 bits hold exactly
    vectors = np.random.default_rng(11).integers(0, 1000, (150, 3)).astype(np.float32)
    problem = MaxDivProblem.new(
        vectors,
        k=20,
        distance_metric=DistanceMetric.l1_manhattan(),
        diversity_metric=diversity_metric,
        constraints=[Constraint(int_set=range(50), min_count=8, max_count=12)],
    )

    def _solve(storage_type: DistanceStorageType) -> MaxDivSolution:
        """Solve the problem with a fixed seed, from distances of the given storage type."""
        return (
            MaxDivSolverBuilder(problem)
            .with_distance_storage(storage_type)
            .set_initialization_strategy(InitializationStrategy.farthest_point(candidate_pool_size=16))
            .add_solver_step(
                OptimizationStep(
                    OptimizationStrategy.smart_swaps(swap_size_max=4, nc_remove_max=4, nc_add_max=4), iterations(100)
                )
            )
            .with_seed(5)
            .build()
            .solve(verbosity=Verbosity.SILENT)
        )

    # --- act --------------------------
    solution_32bit = _solve(DistanceStorageType.FULL_MATRIX)
    solution_16bit = _solve(DistanceStorageType.FULL_MATRIX_16BIT)

    # --- assert -----------------------
    np.testing.assert_array_equal(solution_16bit.i_selected, solution_32bit.i_selected)
    assert solution_16bit.score == solution_32bit.score
    assert "storage=full_matrix_16bit (L1)" in str(solution_16bit)


@pytest.mark.parametrize("is_parallel", [False, True], ids=["single", "parallel"])
def test_a_solve_with_a_storage_type_per_distance_selects_what_one_with_full_matrices_selects(is_parallel: bool):
    """A seeded solve with one 16-bit distance and one lazy distance selects the same items as with 32-bit matrices."""
    # --- arrange ----------------------
    # the coordinates are whole numbers below 1,000, so every L1 and Chebyshev distance is a whole number below
    # 4,096, which 16 bits hold exactly
    vectors = np.random.default_rng(13).integers(0, 1000, (100, 3)).astype(np.float32)
    l1, linf = DistanceMetric.l1_manhattan(), DistanceMetric.linf_chebyshev()
    hybrid = HybridDiversityMetric.geomean_of(
        DiversityMetric.min_separation().over(l1), DiversityMetric.min_separation().over(linf)
    )
    problem = MaxDivProblem.new(vectors, k=10, diversity_metric=hybrid)

    def _solve(
        storage_type: DistanceStorageType, per_distance: dict[DistanceMetric, DistanceStorageType] | None = None
    ) -> MaxDivSolution | ParallelMaxDivSolution:
        """Solve the problem with a fixed seed, with the given storage types."""
        if is_parallel:
            builder = ParallelMaxDivSolverBuilder(problem).with_workers(iterations(100), 2)
        else:
            builder = MaxDivSolverBuilder(problem).with_preset(iterations(100))
        builder.with_distance_storage(storage_type, per_distance=per_distance).with_seed(5)
        return builder.build().solve(verbosity=Verbosity.SILENT)

    # --- act --------------------------
    expected = _solve(DistanceStorageType.FULL_MATRIX)
    solution = _solve(DistanceStorageType.FULL_MATRIX_16BIT, per_distance={linf: DistanceStorageType.LAZY})

    # --- assert -----------------------
    np.testing.assert_array_equal(solution.i_selected, expected.i_selected)
    assert solution.score == expected.score
    assert f"storage=full_matrix_16bit ({l1.label}), lazy ({linf.label})" in str(solution)


def test_a_parallel_solve_reads_16_bit_distances_from_shared_memory():
    """The score of a hybrid metric, solved from 16-bit matrices, matches the score computed from the vectors."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(12).random((60, 3)).astype(np.float32)
    hybrid = HybridDiversityMetric.geomean_of(
        DiversityMetric.min_separation(), DiversityMetric.min_separation().over(DistanceMetric.l1_manhattan())
    )
    problem = MaxDivProblem.new(vectors, k=8, diversity_metric=hybrid)

    # --- act --------------------------
    solution = (
        ParallelMaxDivSolverBuilder(problem)
        .with_workers(iterations(100), 2)
        .with_distance_storage(DistanceStorageType.FULL_MATRIX_16BIT)
        .with_seed(3)
        .build()
        .solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    selected = vectors[solution.i_selected]
    l2 = condensed_distances(selected, DistanceMetric.l2_euclidean()).min()
    l1 = condensed_distances(selected, DistanceMetric.l1_manhattan()).min()
    assert solution.score.diversity == pytest.approx(np.sqrt(l2 * l1), rel=1e-3)
    assert "storage=full_matrix_16bit (L2, L1)" in str(solution)
