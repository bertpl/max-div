import warnings
from contextlib import nullcontext

import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core._warnings import DistanceInputWarning
from max_div._core.constraints import Constraint
from max_div._core.distance_storage import AdoptingDataMatrixProducer, ComputingDataMatrixProducer
from max_div._core.feasibility import FeasibilityStatus
from max_div._core.metrics import (
    DistanceMetric,
    DiversityMetric,
    DiversityObjectiveHybrid,
    DiversityObjectiveSimple,
    HybridDiversityMetric,
)
from max_div._core.metrics._distance import FullMatrixDistanceSpec, VectorDistanceSpec, compute_full_matrix
from max_div._core.problem import DistanceMaxDivProblem, MaxDivProblem, VectorMaxDivProblem

# Every problem flavor is built either through its factory method or through its own constructor.
_ENTRY_POINTS = ["factory", "constructor"]


def _vector_problem(entry_point: str, vectors: np.ndarray, k: int, **kwargs) -> VectorMaxDivProblem:
    """Build a vector problem through `MaxDivProblem.new` or through the flavor's constructor."""
    if entry_point == "factory":
        return MaxDivProblem.new(vectors, k, **kwargs)
    else:
        return VectorMaxDivProblem(
            vectors=vectors,
            k=k,
            distance_metric=kwargs.get("distance_metric", DistanceMetric.l2_euclidean()),
            diversity_metric=kwargs.get("diversity_metric", DiversityMetric.geomean_separation()),
            constraints=kwargs.get("constraints") or [],
        )


def _distance_problem(entry_point: str, distances: np.ndarray, k: int, **kwargs) -> DistanceMaxDivProblem:
    """Build a distance problem through `MaxDivProblem.from_distances` or through the flavor's constructor."""
    if entry_point == "factory":
        return MaxDivProblem.from_distances(distances, k, **kwargs)
    else:
        return DistanceMaxDivProblem(
            distances=distances,
            k=k,
            diversity_metric=kwargs.get("diversity_metric", DiversityMetric.geomean_separation()),
            constraints=kwargs.get("constraints") or [],
        )


def test_problem_properties():
    # --- arrange ----------------------
    problem = VectorMaxDivProblem(
        vectors=np.ones((13, 7), dtype=np.float32),
        k=5,
        distance_metric=DistanceMetric.l2_euclidean(),
        diversity_metric=DiversityMetric.geomean_separation(),
        constraints=[],
    )

    # --- act --------------------------
    n = problem.n
    d = problem.d
    m = problem.m

    # --- assert -----------------------
    assert n == 13
    assert d == 7
    assert m == 0


@pytest.mark.parametrize("con_type", ["list[Constraint]", "None"])
def test_problem_new_happy_path(con_type: str):
    # --- arrange ----------------------
    if con_type == "list[Constraint]":
        constraints = [
            Constraint(int_set={1, 2, 3}, min_count=1, max_count=2),
            Constraint(int_set={3, 4, 5, 6, 7}, min_count=2, max_count=3),
        ]
    else:
        constraints = None

    # --- act --------------------------
    problem = MaxDivProblem.new(
        vectors=np.ones((13, 7), dtype=np.float64),
        k=5,
        distance_metric=DistanceMetric.l1_manhattan(),
        diversity_metric=DiversityMetric.approx_geomean_separation(),
        constraints=constraints,
    )

    # --- assert -----------------------
    assert problem.vectors.dtype == np.float32
    assert np.array_equal(problem.vectors, np.ones((13, 7), dtype=np.float64))
    assert problem.k == 5
    assert problem.distance_metric == DistanceMetric.l1_manhattan()
    assert problem.diversity_metric == DiversityMetric.approx_geomean_separation()
    if constraints is not None:
        assert problem.m == 2
        assert problem.constraints[0] == Constraint(int_set={1, 2, 3}, min_count=1, max_count=2)
        assert problem.constraints[1] == Constraint(int_set={3, 4, 5, 6, 7}, min_count=2, max_count=3)
    else:
        assert problem.m == 0
        assert len(problem.constraints) == 0


@pytest.mark.parametrize(
    "ndims,n,d,k",
    [
        (1, 10, 5, 5),  # vectors 1D
        (2, 0, 5, 2),  # n too small
        (2, 1, 5, 2),  # n too small
        (2, 2, 5, 2),  # n too small
        (2, 10, 0, 3),  # d too small
        (2, 10, 5, 1),  # k too small
        (2, 10, 5, 11),  # k too large
    ],
)
@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_rejects_malformed_vectors_or_k(entry_point: str, ndims: int, n: int, d: int, k: int):
    """Both the factory method and the constructor reject malformed vectors and a k out of range."""
    # --- arrange ----------------------
    vectors = np.ones(100, dtype=np.float64) if ndims == 1 else np.ones((n, d), dtype=np.float64)

    # --- act & assert -----------------
    with pytest.raises(ValueError):
        _ = _vector_problem(entry_point, vectors, k)


@pytest.mark.parametrize(
    "value, reported_value",
    [(np.nan, "nan"), (np.inf, "inf"), (-np.inf, "-inf"), (1e39, "inf")],
    ids=["nan", "inf", "-inf", "too-large-for-float32"],
)
@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_rejects_vectors_that_are_not_finite_as_float32(entry_point: str, value: float, reported_value: str):
    """The error names the first row with a non-finite value, and no numpy overflow warning precedes the error."""
    # --- arrange ----------------------
    vectors = np.ones((10, 5), dtype=np.float64)
    vectors[3, 1] = value
    vectors[7, 0] = np.nan

    # --- act & assert -----------------
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc_info:
            _ = _vector_problem(entry_point, vectors, 3)
    assert str(exc_info.value) == (
        f"Vectors must all be finite (no NaN or inf) as float32; found {reported_value} in row 3."
    )


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_accepts_the_largest_float32_values(entry_point: str):
    """Vectors that float32 can hold are accepted, however large they are."""
    # --- arrange ----------------------
    largest = np.finfo(np.float32).max
    vectors = np.full((10, 5), largest, dtype=np.float64)
    vectors[3] = -largest

    # --- act --------------------------
    problem = _vector_problem(entry_point, vectors, 3)

    # --- assert -----------------------
    assert np.array_equal(problem.vectors, vectors)


@pytest.mark.parametrize("largest_index, valid", [(9, True), (10, False)], ids=["n-1-in-range", "n-out-of-range"])
@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_constraint_index_range_check(entry_point: str, largest_index: int, valid: bool):
    """A constraint index >= n raises at construction naming the constraint; n - 1 is in range."""
    # --- arrange ----------------------
    vectors = np.ones((10, 3), dtype=np.float32)
    distances = np.zeros((10, 10), dtype=np.float32)
    constraints = [
        Constraint(int_set={0, 1}, min_count=1, max_count=2),
        Constraint(int_set={0, 1, largest_index}, min_count=1, max_count=2),
    ]

    def expectation():
        if valid:
            return nullcontext()
        return pytest.raises(ValueError, match=rf"Constraint 1 references item index {largest_index}")

    # --- act & assert -----------------
    with expectation():
        _ = _vector_problem(entry_point, vectors, k=4, constraints=constraints)
    with expectation():
        _ = _distance_problem(entry_point, distances, k=4, constraints=constraints)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_stores_its_constraints_as_a_tuple(entry_point: str):
    """A problem stores its constraints as a tuple, so a later change to the caller's list cannot reach the problem."""
    # --- arrange ----------------------
    constraints = [Constraint(int_set={0, 1}, min_count=1, max_count=2)]
    problem = _vector_problem(entry_point, np.ones((10, 3), dtype=np.float32), k=4, constraints=constraints)

    # --- act --------------------------
    constraints.append(Constraint(int_set={50}, min_count=1, max_count=1))

    # --- assert -----------------------
    assert problem.constraints == (Constraint(int_set={0, 1}, min_count=1, max_count=2),)


def test_problem_new_cosine_zero_vector_raises():
    """COSINE problems reject all-zero vectors at construction time."""

    # --- arrange ----------------------
    vectors = np.ones((10, 3), dtype=np.float32)
    vectors[4, :] = 0.0

    # --- act & assert -----------------
    with pytest.raises(ValueError, match=r"zero vector.*row 4"):
        _ = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.cosine())


def test_problem_new_cosine_non_zero_vectors_ok():
    """COSINE problems accept vector sets without zero rows."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260713)
    vectors = rng.standard_normal((10, 3)).astype(np.float32)

    # --- act --------------------------
    problem = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.cosine())

    # --- assert -----------------------
    assert problem.distance_metric == DistanceMetric.cosine()


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_along_axis_beyond_the_dimension_count_raises(entry_point: str):
    """An along-axis metric that reads a coordinate that the vectors do not have is rejected at construction."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 3)).astype(np.float32)

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="do not have"):
        _ = _vector_problem(entry_point, vectors, k=3, distance_metric=DistanceMetric.along_axis(3))


@pytest.mark.parametrize("k", [None, 3])
def test_problem_new_l2_and_projections_over_1_dimension_raises(k: int | None):
    """The L2-and-projections distance, with or without `k`, needs 2 dimensions and is rejected over 1."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 1)).astype(np.float32)

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="needs at least 2 dimensions"):
        _ = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.l2_and_projections(k=k))


def test_problem_new_accepts_an_l2_and_projections_k_equal_to_its_own():
    """An L2-and-projections distance for the problem's k is accepted, as its own distance or as a hybrid term."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 2)).astype(np.float32)
    hybrid = HybridDiversityMetric.geomean_of(
        DiversityMetric.min_separation().over(DistanceMetric.l2_and_projections(k=3)),
        DiversityMetric.min_separation().over(DistanceMetric.l2_euclidean()),
    )

    # --- act --------------------------
    problem_with_distance = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.l2_and_projections(k=3))
    problem_with_hybrid = MaxDivProblem.new(vectors, k=3, diversity_metric=hybrid)

    # --- assert -----------------------
    assert problem_with_distance.distance_metric == DistanceMetric.l2_and_projections(k=3)
    assert problem_with_hybrid.diversity_metric is hybrid


@pytest.mark.parametrize("is_hybrid_term", [False, True])
def test_problem_new_rejects_an_l2_and_projections_k_that_differs_from_its_own(is_hybrid_term: bool):
    """An L2-and-projections distance for another k is rejected, as the problem's own distance or as a hybrid term."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 2)).astype(np.float32)
    metric = DistanceMetric.l2_and_projections(k=4)
    if is_hybrid_term:
        hybrid = HybridDiversityMetric.geomean_of(
            DiversityMetric.min_separation().over(metric),
            DiversityMetric.min_separation().over(DistanceMetric.l2_euclidean()),
        )
        kwargs = {"diversity_metric": hybrid}
    else:
        kwargs = {"distance_metric": metric}

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="selects k=3"):
        _ = MaxDivProblem.new(vectors, k=3, **kwargs)


def test_problem_new_along_axis_within_the_dimension_count_ok():
    """The last coordinate is a valid axis."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 3)).astype(np.float32)

    # --- act --------------------------
    problem = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.along_axis(2))

    # --- assert -----------------------
    assert problem.distance_metric == DistanceMetric.along_axis(2)


@pytest.mark.parametrize("form", ["vectors", "square", "condensed"])
def test_user_data_matrix_producer_hands_out_the_problems_own_data(form: str):
    """Vectors and a square input are adopted as they are; a condensed input is expanded into an (n, n) buffer."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(0).random((5, 3)).astype(np.float32)
    matrix = compute_full_matrix(vectors, DistanceMetric.l2_euclidean())
    if form == "vectors":
        problem = MaxDivProblem.new(vectors, k=3)
    elif form == "square":
        problem = MaxDivProblem.from_distances(matrix, k=3)
    else:
        problem = MaxDivProblem.from_distances(squareform(matrix), k=3)

    # --- act --------------------------
    producer = problem._user_data_matrix_producer()

    # --- assert -----------------------
    if form == "condensed":
        assert isinstance(producer, ComputingDataMatrixProducer)
        assert producer.shape == (5, 5)
        buffer = np.empty((5, 5), dtype=np.float32)
        producer.compute_into(buffer)
        np.testing.assert_array_equal(buffer, matrix)
    else:
        assert isinstance(producer, AdoptingDataMatrixProducer)
        assert producer.array is (problem.vectors if form == "vectors" else problem.distances)  # ty: ignore[missing-attribute]


# -------------------------------------------------------------------------
#  from_distances
# -------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["square", "condensed"])
def test_problem_from_distances_happy_path(form: str):
    """from_distances accepts square and condensed input, retaining each as given."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260713)
    vectors = rng.standard_normal((10, 4)).astype(np.float32)
    condensed = squareform(compute_full_matrix(vectors, DistanceMetric.l2_euclidean()), checks=False)
    distances = squareform(condensed) if form == "square" else condensed

    # --- act --------------------------
    problem = MaxDivProblem.from_distances(distances, k=4)

    # --- assert -----------------------
    assert isinstance(problem, DistanceMaxDivProblem)
    assert problem.n == 10
    assert problem.k == 4
    assert problem.distances.dtype == np.float32
    assert problem.distances.ndim == (2 if form == "square" else 1)
    np.testing.assert_allclose(problem.full_matrix(), squareform(condensed), rtol=1e-6)


def test_problem_from_distances_new_returns_vector_flavor():
    """The two factories return their respective flavors, both subtypes of MaxDivProblem."""

    # --- arrange / act ----------------
    vector_problem = MaxDivProblem.new(np.ones((5, 2), dtype=np.float32), k=2)
    distance_problem = MaxDivProblem.from_distances(np.ones(10, dtype=np.float32), k=2)

    # --- assert -----------------------
    assert isinstance(vector_problem, VectorMaxDivProblem)
    assert isinstance(distance_problem, DistanceMaxDivProblem)
    assert isinstance(vector_problem, MaxDivProblem)
    assert isinstance(distance_problem, MaxDivProblem)


def _mutated_square(i: int, j: int, value: float) -> np.ndarray:
    """Return the reference 5x5 distance matrix with one entry overwritten (unmirrored, so asymmetric if i != j)."""
    square = squareform(np.arange(1, 11, dtype=np.float32))
    square[i, j] = value
    return square


def _mutated_square_symmetric(i: int, j: int, value: float) -> np.ndarray:
    """Return the reference 5x5 distance matrix with one entry pair overwritten symmetrically."""
    square = squareform(np.arange(1, 11, dtype=np.float32))
    square[i, j] = square[j, i] = value
    return square


@pytest.mark.parametrize(
    "case, distances, k",
    [
        ("non_zero_diagonal", _mutated_square(2, 2, 1.0), 3),
        ("negative_asymmetric_raw", _mutated_square(0, 1, -0.5), 3),  # raw value checked before averaging
        ("negative", _mutated_square_symmetric(0, 1, -1.0), 3),
        ("nan", _mutated_square_symmetric(0, 1, np.nan), 3),
        ("inf", _mutated_square_symmetric(0, 1, np.inf), 3),
        ("bad_condensed_length", np.arange(1, 12, dtype=np.float32), 3),  # length 11 is not triangular
        ("non_square", np.ones((5, 4), dtype=np.float32), 3),
        ("3d", np.ones((5, 5, 5), dtype=np.float32), 3),
        ("too_few_items", np.zeros((2, 2), dtype=np.float32), 2),
        ("k_too_large", squareform(np.arange(1, 11, dtype=np.float32)), 6),
    ],
)
@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_rejects_malformed_distances_or_k(entry_point: str, case: str, distances: np.ndarray, k: int):
    """Both the factory method and the constructor reject malformed distance input with a ValueError."""

    # --- act & assert -----------------
    with pytest.raises(ValueError):
        _ = _distance_problem(entry_point, distances, k=k)


# -------------------------------------------------------------------------
#  from_distances: format retention, zero-copy, and repair
# -------------------------------------------------------------------------
def _reference_square() -> np.ndarray:
    """Return a well-formed 5x5 float32 C-contiguous distance matrix."""
    return np.ascontiguousarray(squareform(np.arange(1, 11, dtype=np.float32)))


@pytest.mark.parametrize("form", ["square", "condensed"])
def test_problem_from_distances_zero_copy_adoption(form: str):
    """Well-formed float32 C-contiguous input is adopted zero-copy, without any warning."""

    # --- arrange ----------------------
    distances = _reference_square() if form == "square" else np.arange(1, 11, dtype=np.float32)

    # --- act --------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        problem = MaxDivProblem.from_distances(distances, k=3)

    # --- assert -----------------------
    assert problem.distances is distances


@pytest.mark.parametrize("form", ["square", "condensed"])
def test_problem_full_matrix_from_either_input_form(form: str):
    """A square input is returned zero-copy; a condensed input expands into the same matrix."""

    # --- arrange ----------------------
    distances = _reference_square() if form == "square" else np.arange(1, 11, dtype=np.float32)
    problem = MaxDivProblem.from_distances(distances, k=3)

    # --- act --------------------------
    matrix = problem.full_matrix()

    # --- assert -----------------------
    assert problem.has_full_matrix is (form == "square")
    assert problem.n == 5
    np.testing.assert_array_equal(matrix, _reference_square())
    assert np.shares_memory(matrix, problem.distances) is (form == "square")


def test_problem_from_distances_asymmetric_repaired_with_warning():
    """Asymmetric square input is symmetrized in place by averaging, disclosed with delta figures."""

    # --- arrange ----------------------
    distances = _reference_square()
    distances[0, 1] = 1.5  # partner [1, 0] stays 1.0 -> mean 1.25

    # --- act --------------------------
    with pytest.warns(DistanceInputWarning, match=r"max \|delta\| = 5\.000e-01"):
        problem = MaxDivProblem.from_distances(distances, k=3)

    # --- assert -----------------------
    assert problem.distances is distances  # zero-copy adoption, hence in-place repair
    assert distances[0, 1] == distances[1, 0] == np.float32(1.25)
    np.testing.assert_array_equal(distances, distances.T)


def test_problem_from_distances_conversion_copy_warns_and_leaves_input_untouched():
    """Input needing a dtype cast warns about the conversion copy; the user's array is not modified."""

    # --- arrange ----------------------
    distances = _reference_square().astype(np.float64)
    distances[0, 1] = 1.5  # asymmetric, so the repair must land in the cast copy only
    original = distances.copy()

    # --- act --------------------------
    with pytest.warns(DistanceInputWarning, match="conversion copy"):
        problem = MaxDivProblem.from_distances(distances, k=3)

    # --- assert -----------------------
    np.testing.assert_array_equal(distances, original)  # user's array untouched
    assert problem.distances.dtype == np.float32
    assert problem.distances[0, 1] == problem.distances[1, 0] == np.float32(1.25)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_distance_input_warning_points_at_the_callers_file(entry_point: str):
    """Through either entry point, the warning names the caller's file.

    The warning names neither a max-div file nor the dataclass-generated __init__.
    """
    # --- arrange ----------------------
    distances = _reference_square().astype(np.float64)

    # --- act --------------------------
    with pytest.warns(DistanceInputWarning, match="conversion copy") as record:
        _ = _distance_problem(entry_point, distances, k=3)

    # --- assert -----------------------
    assert record[0].filename == __file__


def test_problem_from_distances_condensed_conversion_copy_warns():
    """A condensed vector needing a dtype cast warns about the conversion copy."""

    # --- arrange ----------------------
    distances = np.arange(1, 11, dtype=np.float64)

    # --- act --------------------------
    with pytest.warns(DistanceInputWarning, match="conversion copy"):
        problem = MaxDivProblem.from_distances(distances, k=3)

    # --- assert -----------------------
    assert problem.distances.dtype == np.float32


def test_problem_from_distances_condensed_negative_raises():
    """Negative values in condensed input are rejected, as for square input."""

    # --- arrange ----------------------
    distances = np.arange(1, 11, dtype=np.float32)
    distances[3] = -0.001

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="non-negative"):
        _ = MaxDivProblem.from_distances(distances, k=3)


# ==================================================================================================
#  Feasibility diagnostic
# ==================================================================================================
def _problem_with(constraints: list[Constraint], n: int = 20, k: int = 8) -> MaxDivProblem:
    """Build a problem over n random vectors with the given constraints."""
    vectors = np.random.default_rng(0).random((n, 3)).astype(np.float32)
    return MaxDivProblem.new(vectors=vectors, k=k, constraints=constraints)


def test_check_feasibility_proves_a_satisfiable_problem_feasible():
    """A satisfiable problem comes back FEASIBLE, with a selection that satisfies every constraint."""
    # --- arrange ----------------------
    constraints = [
        Constraint(int_set=set(range(10)), min_count=3, max_count=3),
        Constraint(int_set=set(range(10, 20)), min_count=5, max_count=5),
    ]

    # --- act --------------------------
    report = _problem_with(constraints).check_feasibility()

    # --- assert -----------------------
    assert report.status is FeasibilityStatus.FEASIBLE
    assert report.violation == 0.0
    assert report.violation_floor == 0.0
    chosen = set(report.selection.tolist())
    assert all(con.min_count <= len(con.int_set & chosen) <= con.max_count for con in constraints)


def test_check_feasibility_proves_infeasibility_with_a_recheckable_certificate():
    """The multipliers returned must independently reproduce a positive dual value."""
    # --- arrange ----------------------
    constraints = [Constraint(int_set=set(range(20)), min_count=0, max_count=5)]  # every item a member, cap below k

    # --- act --------------------------
    report = _problem_with(constraints).check_feasibility(thorough=True)

    # --- assert -----------------------
    assert report.status is FeasibilityStatus.INFEASIBLE
    assert report.violation_floor > 0.0

    scores = np.zeros(20)
    for i, con in enumerate(constraints):
        for j in con.int_set:
            scores[j] += report.lam_min[i] - report.lam_max[i]
    mins = np.array([con.min_count for con in constraints])
    maxs = np.array([con.max_count for con in constraints])
    dual_value = float(report.lam_min @ mins - report.lam_max @ maxs - np.sort(scores)[-8:].sum())
    assert dual_value > 0.0


def test_check_feasibility_thorough_does_not_change_the_floor():
    """The certified violation floor is exact either way; `thorough` only affects the selection search."""
    # --- arrange ----------------------
    problem = _problem_with([Constraint(int_set=set(range(20)), min_count=0, max_count=5)])

    # --- act --------------------------
    fast = problem.check_feasibility()
    thorough = problem.check_feasibility(thorough=True)

    # --- assert -----------------------
    assert fast.status is thorough.status is FeasibilityStatus.INFEASIBLE
    assert thorough.violation_floor == pytest.approx(fast.violation_floor)
    assert fast.violation_floor == pytest.approx(3.0, abs=1e-6)  # k=8 forced into a max-5 cover: 3 over


def test_check_feasibility_max_iter_is_deprecated_and_ignored():
    """Passing the former iteration budget warns and changes nothing."""
    # --- arrange ----------------------
    problem = _problem_with([Constraint(int_set=set(range(20)), min_count=0, max_count=5)])

    # --- act --------------------------
    default = problem.check_feasibility(thorough=True)
    with pytest.warns(DeprecationWarning, match="max_iter"):
        deprecated = problem.check_feasibility(thorough=True, max_iter=2000)

    # --- assert -----------------------
    assert deprecated.status is default.status
    assert deprecated.violation_floor == default.violation_floor


def test_check_feasibility_reports_unknown_without_claiming_anything():
    """An instance with no certificate and no satisfying selection must not be reported as either proof."""
    # --- arrange ----------------------
    # Two disjoint 5-cycles, each edge needing at least one of its two endpoints: no certificate
    # exists, and no selection of 5 items covers every edge.
    constraints = [
        Constraint(int_set={cycle * 5 + i, cycle * 5 + (i + 1) % 5}, min_count=1, max_count=2)
        for cycle in range(2)
        for i in range(5)
    ]

    # --- act --------------------------
    report = _problem_with(constraints, n=10, k=5).check_feasibility()

    # --- assert -----------------------
    assert report.status is FeasibilityStatus.UNKNOWN
    assert not report.is_certified
    assert report.violation_floor == 0.0
    assert report.violation > 0.0


def test_check_feasibility_on_an_unconstrained_problem():
    """With no constraints every selection satisfies them all, so the verdict is feasible."""
    # --- act --------------------------
    report = _problem_with([]).check_feasibility()

    # --- assert -----------------------
    assert report.status is FeasibilityStatus.FEASIBLE
    assert report.violation_floor == 0.0


def test_check_feasibility_thorough_changes_nothing_without_a_proof():
    """`thorough` only alters the post-proof search, so an unknown verdict is reached identically."""
    # --- arrange ----------------------
    constraints = [
        Constraint(int_set={cycle * 5 + i, cycle * 5 + (i + 1) % 5}, min_count=1, max_count=2)
        for cycle in range(2)
        for i in range(5)
    ]
    problem = _problem_with(constraints, n=10, k=5)

    # --- act --------------------------
    fast = problem.check_feasibility()
    thorough = problem.check_feasibility(thorough=True)

    # --- assert -----------------------
    assert fast.status is thorough.status is FeasibilityStatus.UNKNOWN
    assert fast.violation == thorough.violation
    np.testing.assert_array_equal(fast.selection, thorough.selection)


def test_check_feasibility_reports_where_the_violation_sits():
    """The per-constraint profile describes the returned selection and reproduces its total."""
    # --- arrange ----------------------
    constraints = [
        Constraint(int_set=set(range(12)), min_count=9, max_count=12, weight=3.0),
        Constraint(int_set=set(range(8, 20)), min_count=9, max_count=12, weight=0.5),
    ]

    # --- act --------------------------
    report = _problem_with(constraints).check_feasibility(thorough=True)

    # --- assert -----------------------
    weights = np.array([con.weight for con in constraints])
    assert report.violation_per_constraint.shape[0] == len(constraints)
    assert float(weights @ report.violation_per_constraint) == pytest.approx(report.violation)
    assert report.violation_floor <= report.violation + 1e-9


def test_problem_new_vector_flavor_full_matrix_is_computed_under_its_own_metric():
    """A vector problem holds no matrix; `full_matrix` computes one, preprocessing the vectors for the metric first."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260910)
    vectors = rng.standard_normal((8, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=3, distance_metric=DistanceMetric.cosine())

    # --- act --------------------------
    matrix = problem.full_matrix()

    # --- assert -----------------------
    assert problem.has_full_matrix is False
    np.testing.assert_array_equal(matrix, matrix.T)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.testing.assert_allclose(matrix, 1.0 - unit @ unit.T, atol=1e-6)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_makes_the_vectors_c_contiguous(entry_point: str):
    """A Fortran-ordered input is stored in the C-contiguous float32 form every distance read expects."""

    # --- arrange ----------------------
    vectors = np.asfortranarray(np.random.default_rng(1).random((6, 2), dtype=np.float32))

    # --- act --------------------------
    problem = _vector_problem(entry_point, vectors, k=2)

    # --- assert -----------------------
    assert problem.vectors.flags.c_contiguous
    assert problem.vectors.dtype == np.float32
    np.testing.assert_array_equal(problem.vectors, vectors)


# ==================================================================================================
#  Hybrid diversity metric
# ==================================================================================================
_HYBRID = HybridDiversityMetric.geomean_of(
    DiversityMetric.min_separation(), DiversityMetric.min_separation().over(DistanceMetric.along_axis(1))
)


_USER_DISTANCES = FullMatrixDistanceSpec(matrix_id=0, label="user distances")


def _declared_spec(metric: DistanceMetric) -> VectorDistanceSpec:
    """Return the declared spec of the distances under `metric`, over the user's vectors as given."""
    return VectorDistanceSpec(matrix_id=0, metric=metric, is_matrix_preprocessed=False)


@pytest.mark.parametrize("flavor", ["vectors", "distances"])
def test_problem_diversity_objective_is_simple_for_a_bare_metric(flavor: str):
    """A bare metric reads the problem's own distance: its metric over the vectors, or the given distances."""
    # --- arrange ----------------------
    if flavor == "vectors":
        problem = MaxDivProblem.new(
            np.ones((5, 3), dtype=np.float32),
            k=2,
            distance_metric=DistanceMetric.l1_manhattan(),
            diversity_metric=DiversityMetric.min_separation(),
        )
        expected_spec = _declared_spec(DistanceMetric.l1_manhattan())
    else:
        problem = MaxDivProblem.from_distances(
            np.ones((5, 5)) - np.eye(5), k=2, diversity_metric=DiversityMetric.min_separation()
        )
        expected_spec = _USER_DISTANCES

    # --- act / assert -----------------
    assert problem.diversity_objective == DiversityObjectiveSimple(DiversityMetric.min_separation(), expected_spec)


@pytest.mark.parametrize("flavor", ["vectors", "distances"])
def test_problem_diversity_objective_is_a_hybrid_for_a_hybrid_metric(flavor: str):
    """Each hybrid term reads the problem's own distance, or the metric that the term names."""
    # --- arrange ----------------------
    if flavor == "vectors":
        hybrid = HybridDiversityMetric.mean_of(
            DiversityMetric.min_separation(), DiversityMetric.geomean_separation().over(DistanceMetric.along_axis(1))
        )
        problem = MaxDivProblem.new(np.ones((5, 3), dtype=np.float32), k=2, diversity_metric=hybrid)
        expected_specs = (_declared_spec(DistanceMetric.l2_euclidean()), _declared_spec(DistanceMetric.along_axis(1)))
    else:
        hybrid = HybridDiversityMetric.mean_of(DiversityMetric.min_separation(), DiversityMetric.geomean_separation())
        problem = MaxDivProblem.from_distances(np.ones((5, 5)) - np.eye(5), k=2, diversity_metric=hybrid)
        expected_specs = (_USER_DISTANCES, _USER_DISTANCES)

    # --- act --------------------------
    objective = problem.diversity_objective

    # --- assert -----------------------
    assert problem.diversity_metric is hybrid
    assert isinstance(objective, DiversityObjectiveHybrid)
    assert tuple(term.distance_spec for term in objective.terms) == expected_specs


def test_a_bare_term_and_a_term_over_the_problems_own_metric_read_one_distance_spec():
    """A hybrid that names the problem's own metric beside a bare term declares 1 distance spec for both."""
    # --- arrange ----------------------
    hybrid = HybridDiversityMetric.geomean_of(
        DiversityMetric.min_separation(), DiversityMetric.mean_separation().over(DistanceMetric.l2_euclidean())
    )
    problem = MaxDivProblem.new(np.ones((5, 3), dtype=np.float32), k=2, diversity_metric=hybrid)

    # --- act / assert -----------------
    assert problem.diversity_objective.distinct_distance_specs() == (_declared_spec(DistanceMetric.l2_euclidean()),)


def test_problem_new_hybrid_term_along_axis_beyond_the_dimension_count_raises():
    with pytest.raises(ValueError, match="reads a coordinate that 1-dimensional vectors do not have"):
        MaxDivProblem.new(np.ones((5, 1), dtype=np.float32), k=2, diversity_metric=_HYBRID)


def test_problem_new_hybrid_term_over_cosine_rejects_a_zero_vector():
    # --- arrange ----------------------
    vectors = np.ones((5, 3), dtype=np.float32)
    vectors[2] = 0.0
    hybrid = HybridDiversityMetric.geomean_of(
        DiversityMetric.min_separation(), DiversityMetric.min_separation().over(DistanceMetric.cosine())
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="undefined for zero vectors"):
        MaxDivProblem.new(vectors, k=2, diversity_metric=hybrid)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_problem_rejects_a_hybrid_term_with_its_own_distance_metric_over_distances(entry_point: str):
    """A problem built from distances has no vectors, so a hybrid term cannot name a distance metric."""
    with pytest.raises(ValueError, match="has no vectors"):
        _distance_problem(entry_point, np.ones((5, 5)) - np.eye(5), k=2, diversity_metric=_HYBRID)
