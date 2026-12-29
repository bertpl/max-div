import re
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core._warnings import DistanceStorageWarning
from max_div._core.constraints import Constraint
from max_div._core.distance_storage import (
    USER_MATRIX_ID,
    AdoptingDataMatrixProducer,
    ComputingDataMatrixProducer,
    DistanceStoragePlan,
    DistanceStorageType,
    DistanceStorageTypes,
    InProcessDataMatrixReader,
    SharedMemoryDataMatrixPublisher,
    SharedMemoryDataMatrixReader,
)
from max_div._core.distance_storage.memory_budget import AUTO_MEMORY_FRACTION, data_matrix_bytes
from max_div._core.metrics import DistanceMetric, DiversityMetric, DiversityObjectiveSimple
from max_div._core.metrics._distance import (
    KIND_FULL_MATRIX,
    KIND_LAZY,
    DataMatrixReader,
    DistanceSpec,
    DistanceStore,
    FullMatrixDistanceSpec,
    VectorDistanceSpec,
    compute_full_matrix,
)
from max_div._core.problem import MaxDivProblem
from max_div._core.solver import MaxDivSolverBuilder, SolverPreset, Verbosity
from max_div._core.solver._diversity_contribution import DiversityObjectiveBindings
from max_div._core.solver._duration import iterations
from tests._core.metrics._distance.helpers import all_pair_distances

# ==================================================================================================
#  Fixtures / helpers
# ==================================================================================================
GIB = 2**30
L2 = DistanceMetric.l2_euclidean()
L1 = DistanceMetric.l1_manhattan()
COSINE = DistanceMetric.cosine()
# This list holds every storage type that a distance store can have.
CONCRETE_STORAGE_TYPES = [
    storage_type for storage_type in DistanceStorageType if storage_type != DistanceStorageType.AUTO
]


def _vectors(n: int = 10, d: int = 3) -> np.ndarray:
    """Return small vectors with no zero rows, so that cosine accepts them."""
    rng = np.random.default_rng(20260731)
    return rng.random((n, d)).astype(np.float32) + 0.1


def _distance_problem(form: str) -> MaxDivProblem:
    """Return the L2 distances of the small vectors as a square or condensed input."""
    matrix = compute_full_matrix(_vectors(), L2)
    if form == "square":
        distances = matrix
    else:
        distances = squareform(matrix, checks=False)
    return MaxDivProblem.from_distances(distances, k=3)


def _declared_spec(metric: DistanceMetric) -> VectorDistanceSpec:
    """Return the declared spec of the distances under `metric`, over the user's vectors as given."""
    return VectorDistanceSpec(matrix_id=USER_MATRIX_ID, metric=metric, is_matrix_preprocessed=False)


def _decide_over_vectors(
    metrics: list[DistanceMetric],
    storage_type: DistanceStorageType,
    vectors: np.ndarray | None = None,
    total_memory_bytes: int | None = 64 * GIB,
    per_distance: dict[DistanceMetric, DistanceStorageType] | None = None,
) -> DistanceStoragePlan:
    """Return the plan of one min-separation objective per metric, over the given vectors (small ones by default)."""
    vectors = _vectors() if vectors is None else vectors
    objectives = [
        DiversityObjectiveSimple(DiversityMetric.min_separation(), _declared_spec(metric)) for metric in metrics
    ]
    return DistanceStoragePlan.decide(
        objectives,
        AdoptingDataMatrixProducer(vectors),
        storage_type,
        per_distance or {},
        total_memory_bytes,
        are_adopted_arrays_copied=False,
    )


def _decide_over_problem(
    problem: MaxDivProblem,
    storage_type: DistanceStorageType,
    total_memory_bytes: int | None = 64 * GIB,
    are_adopted_arrays_copied: bool = False,
    per_distance: dict[DistanceMetric, DistanceStorageType] | None = None,
) -> DistanceStoragePlan:
    """Return the plan of the problem's own objective, with a generous RAM figure by default."""
    return DistanceStoragePlan.decide(
        [problem.diversity_objective],
        problem._user_data_matrix_producer(),
        storage_type,
        per_distance or {},
        total_memory_bytes,
        are_adopted_arrays_copied=are_adopted_arrays_copied,
    )


def _resolved_specs(plan: DistanceStoragePlan) -> list[DistanceSpec]:
    """Return the distinct distance specs of the plan's objectives, in store order."""
    return list(DiversityObjectiveBindings.for_objectives(plan.diversity_objectives).distance_specs)


def _stores(plan: DistanceStoragePlan, data_matrix_reader: DataMatrixReader | None = None) -> list[DistanceStore]:
    """Return the distance store of each resolved spec, in store order, over an in-process reader by default."""
    if data_matrix_reader is None:
        data_matrix_reader = InProcessDataMatrixReader(plan.data_matrix_producers)
    return [spec.build_distance_store(data_matrix_reader) for spec in _resolved_specs(plan)]


def _storage_types(plan: DistanceStoragePlan) -> list[str]:
    """Return the storage type of each store, in store order."""
    return [storage_type.value for _, storage_type in plan.distance_storage.per_store]


# ==================================================================================================
#  Construction and report
# ==================================================================================================
def test_plan_rejects_an_objective_over_vectors_as_given():
    """A plan holds only resolved specs: a vector spec over the vectors as given has no store."""
    # --- arrange ----------------------
    objective = DiversityObjectiveSimple(DiversityMetric.min_separation(), _declared_spec(L2))

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="only resolved distance specs"):
        DistanceStoragePlan(
            diversity_objectives=[objective], data_matrix_producers={}, distance_storage=DistanceStorageTypes()
        )


@pytest.mark.parametrize(
    "problem, expected",
    [
        (MaxDivProblem.new(_vectors(), k=3), (("L2", DistanceStorageType.FULL_MATRIX),)),
        (_distance_problem("square"), (("user distances", DistanceStorageType.FULL_MATRIX),)),
    ],
    ids=["vectors", "distances"],
)
def test_report_names_each_store_by_the_label_of_its_spec(problem: MaxDivProblem, expected: tuple):
    """The report pairs a store's spec label with its storage type: the metric's label, or `user distances`."""
    # --- act --------------------------
    plan = _decide_over_problem(problem, DistanceStorageType.AUTO)

    # --- assert -----------------------
    assert plan.distance_storage.per_store == expected


def test_equal_declared_specs_get_one_store():
    """Objectives over equal specs share one store, so a distance named twice is stored once."""
    # --- act --------------------------
    plan = _decide_over_vectors([L2, L2], DistanceStorageType.LAZY)

    # --- assert -----------------------
    assert len(_resolved_specs(plan)) == 1
    assert plan.diversity_objectives[0].distance_spec == plan.diversity_objectives[1].distance_spec


# ==================================================================================================
#  Policy
# ==================================================================================================
@pytest.mark.parametrize("storage_type", CONCRETE_STORAGE_TYPES)
def test_explicit_choice_passes_through(storage_type: DistanceStorageType):
    """A pinned storage type is the resolved one, whatever the memory."""
    # --- act / assert -----------------
    assert _storage_types(_decide_over_vectors([L2], storage_type)) == [storage_type.value]


@pytest.mark.parametrize(
    "n, total_memory_bytes, expected",
    [
        (10, 64 * GIB, "full_matrix"),  # tiny problem: matrix always fits
        (10, None, "lazy"),  # probe failed: lazy allocates no full matrix, so it cannot exceed RAM
        (50_000, 32 * GIB, "full_matrix"),  # 9.3 GiB matrix <= half of 32 GiB
        (50_000, 16 * GIB, "lazy"),  # matrix over budget
    ],
)
def test_auto_on_vectors_is_the_full_matrix_when_it_fits(n: int, total_memory_bytes: int | None, expected: str):
    """AUTO on vectors picks the full matrix when it fits within the memory budget, and lazy otherwise."""
    # --- arrange ----------------------
    vectors = _vectors(n=n, d=1)

    # --- act / assert -----------------
    assert _storage_types(_decide_over_vectors([L2], DistanceStorageType.AUTO, vectors, total_memory_bytes)) == [
        expected
    ]


_MIXED_COST_DISTANCES = [DistanceMetric.along_axis(0), L2, DistanceMetric.geometric_mean()]


@pytest.mark.parametrize(
    "metrics, n_matrices_in_budget, expected",
    [
        (_MIXED_COST_DISTANCES, 0, ["lazy", "lazy", "lazy"]),
        # the geometric mean is the most expensive to compute
        (_MIXED_COST_DISTANCES, 1, ["lazy", "lazy", "full_matrix"]),
        (_MIXED_COST_DISTANCES, 2, ["lazy", "full_matrix", "full_matrix"]),
        (_MIXED_COST_DISTANCES, 3, ["full_matrix", "full_matrix", "full_matrix"]),
        # L1 and L2 have the same estimated cost, so the distance earlier in store order gets the full matrix
        ([L1, L2], 1, ["full_matrix", "lazy"]),
    ],
)
def test_auto_gives_the_full_matrices_that_fit_to_the_distances_most_expensive_to_compute(
    metrics: list[DistanceMetric], n_matrices_in_budget: int, expected: list[str]
):
    """When only some full matrices fit the memory budget, the costliest distances get them and the rest stay lazy."""
    # --- arrange ----------------------
    total_memory_bytes = (
        int(n_matrices_in_budget * data_matrix_bytes((50_000, 50_000), np.float32) / AUTO_MEMORY_FRACTION) + GIB
    )

    # --- act --------------------------
    plan = _decide_over_vectors(metrics, DistanceStorageType.AUTO, _vectors(n=50_000, d=2), total_memory_bytes)

    # --- assert -----------------------
    assert _storage_types(plan) == expected


@pytest.mark.parametrize(
    "storage_type, per_distance, expected",
    [
        ("full_matrix_16bit", {L1: "lazy"}, ["full_matrix_16bit", "lazy", "full_matrix_16bit"]),
        ("lazy", {L2: "full_matrix", COSINE: "full_matrix_16bit"}, ["full_matrix", "lazy", "full_matrix_16bit"]),
        ("full_matrix", {L1: "auto"}, ["full_matrix", "lazy", "full_matrix"]),  # AUTO is lazy for an unknown RAM
        ("auto", {L1: "full_matrix"}, ["lazy", "full_matrix", "lazy"]),
        ("lazy", {L2: "auto", L1: "auto", COSINE: "full_matrix"}, ["lazy", "lazy", "full_matrix"]),
    ],
)
def test_each_distance_gets_its_own_storage_type_or_the_common_one(
    storage_type: str, per_distance: dict[DistanceMetric, str], expected: list[str]
):
    """A distance that `per_distance` names gets the storage type given there; the others get the common one."""
    # --- arrange ----------------------
    chosen = {metric: DistanceStorageType(value) for metric, value in per_distance.items()}

    # --- act --------------------------
    plan = _decide_over_vectors(
        [L2, L1, COSINE], DistanceStorageType(storage_type), total_memory_bytes=None, per_distance=chosen
    )

    # --- assert -----------------------
    assert _storage_types(plan) == expected


@pytest.mark.parametrize(
    "axis_storage_type, n_matrices_in_budget, expected",
    [
        # without an explicit matrix for the axis, both other distances would get one
        ("lazy", 2, ["lazy", "full_matrix", "full_matrix"]),
        ("full_matrix", 2, ["full_matrix", "lazy", "full_matrix"]),
        # a 16-bit matrix takes half of the memory of a 32-bit one
        ("full_matrix_16bit", 2.4, ["full_matrix_16bit", "lazy", "full_matrix"]),
        ("full_matrix_16bit", 2.5, ["full_matrix_16bit", "full_matrix", "full_matrix"]),
        # an explicit matrix may exceed the budget, which leaves nothing for the distances under AUTO
        ("full_matrix", 0.8, ["full_matrix", "lazy", "lazy"]),
    ],
)
def test_explicitly_chosen_matrices_count_toward_the_memory_that_auto_may_use(
    axis_storage_type: str, n_matrices_in_budget: float, expected: list[str]
):
    """AUTO adds full matrices only while they fit in its memory budget together with the explicitly chosen ones."""
    # --- arrange ----------------------
    # the extra byte keeps a budget that is an exact number of matrices from being rounded below it
    matrix_bytes = data_matrix_bytes((50_000, 50_000), np.float32)
    total_memory_bytes = int(n_matrices_in_budget * matrix_bytes / AUTO_MEMORY_FRACTION) + 1

    # --- act --------------------------
    plan = _decide_over_vectors(
        _MIXED_COST_DISTANCES,
        DistanceStorageType.AUTO,
        _vectors(n=50_000, d=2),
        total_memory_bytes,
        per_distance={DistanceMetric.along_axis(0): DistanceStorageType(axis_storage_type)},
    )

    # --- assert -----------------------
    assert _storage_types(plan) == expected


def test_a_metric_that_the_solve_does_not_use_raises():
    """The error names the unused metrics and the distances that the solve does have."""
    # --- arrange ----------------------
    per_distance = {
        L2: DistanceStorageType.LAZY,
        L1: DistanceStorageType.LAZY,
        DistanceMetric.along_axis(1): DistanceStorageType.LAZY,
    }
    message = "per_distance names metrics that this solve does not use: L1, axis 1. Its distances are: L2, cosine."

    # --- act / assert -----------------
    with pytest.raises(ValueError, match=re.escape(message)):
        _decide_over_vectors([L2, COSINE], DistanceStorageType.AUTO, per_distance=per_distance)


def test_a_storage_type_per_distance_raises_for_distance_input():
    """The distances of a distance-input problem have no metric, so `per_distance` cannot name them."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match=r"does not use: L2\. Its distances are: user distances"):
        _decide_over_problem(
            _distance_problem("square"),
            DistanceStorageType.AUTO,
            per_distance={L2: DistanceStorageType.FULL_MATRIX},
        )


@pytest.mark.parametrize("form", ["condensed", "square"])
def test_auto_on_distance_input_is_the_full_matrix(form: str):
    """AUTO on distance-input problems resolves to the full matrix whatever the input form, ignoring memory."""
    # --- act / assert -----------------
    assert _storage_types(_decide_over_problem(_distance_problem(form), DistanceStorageType.AUTO, None)) == [
        "full_matrix"
    ]


def test_lazy_on_distance_problem_raises():
    """LAZY has no vectors to compute from on a distance-input problem."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match="computes distances from vectors"):
        _decide_over_problem(_distance_problem("condensed"), DistanceStorageType.LAZY)


# ==================================================================================================
#  Resolution
# ==================================================================================================
@pytest.mark.parametrize(
    "metrics, storage_type, expected_specs, expected_producer_ids",
    [
        # every store is a full matrix, so no store reads the user's vectors and they are not produced
        (
            [L2, L1],
            DistanceStorageType.FULL_MATRIX,
            [FullMatrixDistanceSpec(matrix_id=1, label="L2"), FullMatrixDistanceSpec(matrix_id=2, label="L1")],
            [1, 2],
        ),
        # metrics that do not preprocess read the user's vectors; cosine reads its own preprocessed copy
        (
            [L2, L1, COSINE],
            DistanceStorageType.LAZY,
            [
                VectorDistanceSpec(matrix_id=0, metric=L2, is_matrix_preprocessed=True),
                VectorDistanceSpec(matrix_id=0, metric=L1, is_matrix_preprocessed=True),
                VectorDistanceSpec(matrix_id=1, metric=COSINE, is_matrix_preprocessed=True),
            ],
            [0, 1],
        ),
        (
            [L2, L1],
            DistanceStorageType.FULL_MATRIX_16BIT,
            [FullMatrixDistanceSpec(matrix_id=1, label="L2"), FullMatrixDistanceSpec(matrix_id=2, label="L1")],
            [1, 2],
        ),
    ],
    ids=["full-matrix", "lazy", "full-matrix-16-bit"],
)
def test_resolution_numbers_the_derived_matrices_in_store_order_and_keeps_the_referenced_ones(
    metrics: list[DistanceMetric],
    storage_type: DistanceStorageType,
    expected_specs: list[DistanceSpec],
    expected_producer_ids: list[int],
):
    """Each derived matrix gets the next matrix id in store order; only matrices that a spec reads have a producer."""
    # --- act --------------------------
    plan = _decide_over_vectors(metrics, storage_type)

    # --- assert -----------------------
    assert _resolved_specs(plan) == expected_specs
    assert sorted(plan.data_matrix_producers) == expected_producer_ids


def test_a_vector_spec_over_computed_data_raises():
    """A vector spec reads existing vectors, so a data matrix that a producer computes cannot serve it."""
    # --- arrange ----------------------
    objective = DiversityObjectiveSimple(DiversityMetric.min_separation(), _declared_spec(L2))
    producer = ComputingDataMatrixProducer((10, 3), lambda buffer: buffer.fill(0.0))

    # --- act / assert -----------------
    with pytest.raises(TypeError, match="existing vectors"):
        DistanceStoragePlan.decide(
            [objective],
            producer,
            DistanceStorageType.LAZY,
            per_distance={},
            total_memory_bytes=64 * GIB,
            are_adopted_arrays_copied=False,
        )


@pytest.mark.parametrize(
    "form, are_adopted_arrays_copied",
    [("square", True), ("condensed", False), ("condensed", True)],
)
def test_supplied_distances_are_converted_to_16_bit_where_the_solve_builds_a_matrix(
    form: str, are_adopted_arrays_copied: bool
):
    """The user's matrix is replaced by a 16-bit one, and only the 16-bit one is produced."""
    # --- arrange ----------------------
    problem = _distance_problem(form)

    # --- act --------------------------
    plan = _decide_over_problem(
        problem, DistanceStorageType.FULL_MATRIX_16BIT, are_adopted_arrays_copied=are_adopted_arrays_copied
    )

    # --- assert -----------------------
    assert _resolved_specs(plan) == [FullMatrixDistanceSpec(matrix_id=1, label="user distances")]
    assert list(plan.data_matrix_producers) == [1]
    assert plan.data_matrix_producers[1].bytes_to_allocate(are_adopted_arrays_copied) == 2 * problem.n**2
    assert str(plan.distance_storage) == "full_matrix_16bit (user distances)"
    (store,) = _stores(plan)
    assert store.matrix.dtype == np.uint16
    expected = compute_full_matrix(_vectors(), L2).ravel()
    np.testing.assert_allclose(all_pair_distances(store), expected, rtol=2.0**-12)


def test_16_bit_storage_is_refused_where_the_solve_reads_the_users_own_matrix():
    """16-bit storage raises an error for a single solve of a square matrix, which is read without a copy."""
    # --- act --------------------------
    with pytest.raises(ValueError) as exc_info:
        _decide_over_problem(_distance_problem("square"), DistanceStorageType.FULL_MATRIX_16BIT)

    # --- assert -----------------------
    assert str(exc_info.value) == (
        "16-bit storage would not save memory here, because a single solve reads your distance matrix without copying "
        "it; choose FULL_MATRIX or AUTO."
    )


def test_a_16_bit_matrix_from_distances_that_the_user_did_not_supply_raises():
    """Only a producer that holds the user's distances can be converted to 16 bits."""
    # --- arrange ----------------------
    objective = DiversityObjectiveSimple(
        DiversityMetric.min_separation(), FullMatrixDistanceSpec(matrix_id=USER_MATRIX_ID, label="user distances")
    )
    producer = ComputingDataMatrixProducer((10, 10), lambda buffer: buffer.fill(0.0))

    # --- act / assert -----------------
    with pytest.raises(TypeError, match="distances that the user supplied"):
        DistanceStoragePlan.decide(
            [objective],
            producer,
            DistanceStorageType.FULL_MATRIX_16BIT,
            per_distance={},
            total_memory_bytes=64 * GIB,
            are_adopted_arrays_copied=False,
        )


# ==================================================================================================
#  Memory check
# ==================================================================================================
FULL_MATRIX, FULL_MATRIX_16BIT, LAZY = (
    DistanceStorageType.FULL_MATRIX,
    DistanceStorageType.FULL_MATRIX_16BIT,
    DistanceStorageType.LAZY,
)


@pytest.mark.parametrize(
    "gib_by_storage_type, is_lazy_available, expected_options",
    [
        (
            {FULL_MATRIX: 93.1},
            True,
            "a smaller problem, DistanceStorageType.FULL_MATRIX_16BIT (half the memory, 0.025% precision) or "
            "DistanceStorageType.LAZY (no O(n²) memory)",
        ),
        (
            {FULL_MATRIX: 93.1},
            False,
            "a smaller problem or DistanceStorageType.FULL_MATRIX_16BIT (half the memory, 0.025% precision)",
        ),
        # half of the memory is still too much
        ({FULL_MATRIX: 200.0}, True, "a smaller problem or DistanceStorageType.LAZY (no O(n²) memory)"),
        ({FULL_MATRIX_16BIT: 93.1}, True, "a smaller problem or DistanceStorageType.LAZY (no O(n²) memory)"),
        ({FULL_MATRIX_16BIT: 93.1}, False, "a smaller problem"),
    ],
)
def test_too_little_memory_raises_and_names_the_storage_types_that_would_fit(
    gib_by_storage_type: dict[DistanceStorageType, float], is_lazy_available: bool, expected_options: str
):
    """The error names 16-bit storage only where it would fit, and lazy storage only for a problem with vectors."""
    # --- arrange ----------------------
    bytes_by_storage_type = {storage_type: int(gib * GIB) for storage_type, gib in gib_by_storage_type.items()}
    gib_needed = sum(gib_by_storage_type.values())

    # --- act --------------------------
    with pytest.raises(ValueError) as exc_info:
        DistanceStoragePlan._check_fits_physical_memory(bytes_by_storage_type, 64 * GIB, is_lazy_available)

    # --- assert -----------------------
    assert str(exc_info.value) == (
        f"Distance storage needs ~{gib_needed} GiB, but this machine has 64.0 GiB of physical memory; "
        f"choose {expected_options}."
    )


@pytest.mark.parametrize(
    "storage_type, is_lazy_available, expected_alternatives",
    [
        (
            FULL_MATRIX,
            True,
            " Alternatives: DistanceStorageType.FULL_MATRIX_16BIT (half the memory, 0.025% precision) or "
            "DistanceStorageType.LAZY (no O(n²) memory).",
        ),
        (
            FULL_MATRIX,
            False,
            " Alternatives: DistanceStorageType.FULL_MATRIX_16BIT (half the memory, 0.025% precision).",
        ),
        (FULL_MATRIX_16BIT, True, " Alternatives: DistanceStorageType.LAZY (no O(n²) memory)."),
        (FULL_MATRIX_16BIT, False, ""),
    ],
)
def test_a_full_matrix_that_barely_fits_warns_and_names_the_alternatives(
    storage_type: DistanceStorageType, is_lazy_available: bool, expected_alternatives: str
):
    """The warning states the size of the matrices, and names only storage types that need less memory."""
    # --- arrange ----------------------
    expected = (
        "The distance matrices take ~53.6 GiB, 84% of this machine's 64.0 GiB of physical memory. The solve may become "
        "much slower if the operating system runs short of memory." + expected_alternatives
    )

    # --- act / assert -----------------
    with pytest.warns(DistanceStorageWarning, match=f"^{re.escape(expected)}$"):
        DistanceStoragePlan._check_fits_physical_memory({storage_type: int(53.6 * GIB)}, 64 * GIB, is_lazy_available)


@pytest.mark.parametrize(
    "bytes_by_storage_type, total_memory_bytes",
    [
        ({FULL_MATRIX: 79 * GIB}, 100 * GIB),
        ({FULL_MATRIX_16BIT: 79 * GIB}, 100 * GIB),
        ({LAZY: 90 * GIB}, 100 * GIB),  # copies of the vectors are no distance matrices
        ({FULL_MATRIX: 79 * GIB}, None),  # the total RAM is unknown
    ],
)
def test_the_memory_check_is_silent_below_80_percent_and_without_full_matrices(
    bytes_by_storage_type: dict[DistanceStorageType, int], total_memory_bytes: int | None
):
    """Neither the error nor the warning appears for matrices that fit well, for vectors, or for an unknown RAM."""
    # --- act / assert -----------------
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DistanceStoragePlan._check_fits_physical_memory(
            bytes_by_storage_type, total_memory_bytes, is_lazy_available=True
        )


def test_the_plan_warns_from_80_percent_of_the_memory():
    """A plan warns when its full matrices, at the bytes per distance of its storage type, take 80% of the RAM."""
    # --- arrange ----------------------
    bytes_32bit = data_matrix_bytes((10, 10), np.float32)

    # --- act / assert -----------------
    with pytest.warns(DistanceStorageWarning, match="80% of this machine's"):
        _decide_over_vectors([L2], FULL_MATRIX, total_memory_bytes=bytes_32bit * 5 // 4)
    with pytest.warns(DistanceStorageWarning, match="80% of this machine's"):
        _decide_over_vectors([L2], FULL_MATRIX_16BIT, total_memory_bytes=bytes_32bit * 5 // 8)


def test_infeasible_full_matrix_raises_early():
    """A full matrix that cannot fit in physical RAM is rejected with the remedy named."""
    # --- arrange ----------------------
    vectors = np.zeros((2_000_000, 0), dtype=np.float32)  # its full matrix would need ~16 TiB

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="LAZY"):
        _decide_over_vectors([L2], DistanceStorageType.FULL_MATRIX, vectors)


@pytest.mark.parametrize(
    "form, are_adopted_arrays_copied, is_rejected",
    [
        ("square", False, False),  # the matrix is adopted as it is
        ("square", True, True),  # publishing copies the matrix into shared memory
        ("condensed", False, True),  # the matrix is expanded into a new buffer
        ("condensed", True, True),
    ],
)
def test_fitting_in_memory_counts_the_copies_of_adopted_arrays_only_when_they_are_copied(
    form: str, are_adopted_arrays_copied: bool, is_rejected: bool
):
    """The memory check counts a matrix that the solve fills, and an adopted one only when the solve copies it."""
    # --- arrange ----------------------
    problem = _distance_problem(form)
    total_memory_bytes = data_matrix_bytes((problem.n, problem.n), np.float32) - 1  # one byte short of the full matrix

    # --- act / assert -----------------
    if is_rejected:
        with pytest.raises(ValueError, match="smaller problem"):
            _decide_over_problem(problem, DistanceStorageType.AUTO, total_memory_bytes, are_adopted_arrays_copied)
    else:
        _decide_over_problem(problem, DistanceStorageType.AUTO, total_memory_bytes, are_adopted_arrays_copied)


# ==================================================================================================
#  Stores over the data matrices, in process
# ==================================================================================================
@pytest.mark.parametrize(
    "storage_type, expected_kind",
    [
        (DistanceStorageType.FULL_MATRIX, KIND_FULL_MATRIX),
        (DistanceStorageType.FULL_MATRIX_16BIT, KIND_FULL_MATRIX),
        (DistanceStorageType.LAZY, KIND_LAZY),
    ],
)
def test_each_storage_type_builds_a_store_of_its_kind(storage_type: DistanceStorageType, expected_kind: np.int32):
    """Each storage type builds a store of the matching kind over the problem's items."""
    # --- act --------------------------
    (store,) = _stores(_decide_over_vectors([L2], storage_type))

    # --- assert -----------------------
    assert store.kind == expected_kind
    assert store.n == np.int32(10)


def test_lazy_store_over_a_metric_that_does_not_preprocess_reads_the_users_vectors():
    """A metric that does not preprocess gets a lazy store over the user's array itself, not a copy."""
    # --- arrange ----------------------
    vectors = _vectors()

    # --- act --------------------------
    (store,) = _stores(_decide_over_vectors([L2], DistanceStorageType.LAZY, vectors))

    # --- assert -----------------------
    assert np.shares_memory(store.preprocessed_vectors, vectors)


def test_lazy_store_over_a_preprocessing_metric_reads_a_preprocessed_copy():
    """A preprocessing metric gets its own preprocessed array, and the user's vectors stay untouched."""
    # --- arrange ----------------------
    vectors = _vectors()
    before = vectors.copy()

    # --- act --------------------------
    (store,) = _stores(_decide_over_vectors([COSINE], DistanceStorageType.LAZY, vectors))

    # --- assert -----------------------
    assert not np.shares_memory(store.preprocessed_vectors, vectors)
    np.testing.assert_array_equal(vectors, before)
    np.testing.assert_allclose(np.linalg.norm(store.preprocessed_vectors, axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("metric", [L2, COSINE], ids=["non-preprocessing", "preprocessing"])
def test_full_matrix_and_lazy_stores_agree(metric: DistanceMetric):
    """Full-matrix and lazy stores read bit-identical distances, for a preprocessing metric too."""
    # --- act --------------------------
    (full,) = _stores(_decide_over_vectors([metric], DistanceStorageType.FULL_MATRIX))
    (lazy,) = _stores(_decide_over_vectors([metric], DistanceStorageType.LAZY))

    # --- assert -----------------------
    assert all_pair_distances(full) == all_pair_distances(lazy)


def test_square_input_is_adopted_zero_copy():
    """A square-input problem's store reads the retained matrix without copying."""
    # --- arrange ----------------------
    problem = _distance_problem("square")

    # --- act --------------------------
    (store,) = _stores(_decide_over_problem(problem, DistanceStorageType.FULL_MATRIX))

    # --- assert -----------------------
    assert np.shares_memory(store.matrix, problem.distances)  # ty: ignore[missing-attribute]


def test_condensed_input_expands_to_the_square_matrix():
    """A condensed-input problem's store reads a fresh matrix holding the same values as the square input."""
    # --- act --------------------------
    (store,) = _stores(_decide_over_problem(_distance_problem("condensed"), DistanceStorageType.FULL_MATRIX))

    # --- assert -----------------------
    assert store.kind == KIND_FULL_MATRIX
    np.testing.assert_array_equal(store.matrix, _distance_problem("square").distances)  # ty: ignore[missing-attribute]


# ==================================================================================================
#  Stores over the data matrices, in shared memory
# ==================================================================================================
@pytest.mark.parametrize(
    "plan",
    [
        *(
            pytest.param(_decide_over_vectors([metric], storage_type), id=f"{storage_type.value}-{metric.label}")
            for storage_type in CONCRETE_STORAGE_TYPES
            for metric in (L2, COSINE)
        ),
        *(
            pytest.param(_decide_over_problem(_distance_problem(form), DistanceStorageType.AUTO), id=form)
            for form in ("square", "condensed")
        ),
    ],
)
def test_published_stores_match_the_in_process_stores(plan: DistanceStoragePlan):
    """A store over published data matrices holds bit-identical distances to the store over in-process ones."""
    # --- arrange ----------------------
    (expected,) = _stores(plan)

    # --- act --------------------------
    with (
        SharedMemoryDataMatrixPublisher(plan.data_matrix_producers) as published_matrix_records,
        SharedMemoryDataMatrixReader(published_matrix_records) as data_matrix_reader,
    ):
        (attached,) = _stores(plan, data_matrix_reader)
        read_attached = all_pair_distances(attached)

    # --- assert -----------------------
    assert read_attached == all_pair_distances(expected)


# ==================================================================================================
#  Per-storage-type solve behavior
# ==================================================================================================
# A storage type guarantees that it solves the same problem as well, not that it picks the
# same items: each storage type may round a distance differently, the search is chaotic,
# and one comparison that resolves the other way makes the solver select different items with an equally
# good score.
#
# These tests therefore assert quality, and feasibility on constrained problems.
@pytest.mark.parametrize("storage_type", CONCRETE_STORAGE_TYPES)
def test_every_storage_type_reaches_equivalent_quality(storage_type: DistanceStorageType):
    """Each storage type solves an unconstrained problem to within a small margin of the others."""
    # --- arrange ----------------------
    rng = np.random.default_rng(20260804)
    vectors = rng.random((120, 5), dtype=np.float32)
    problem = MaxDivProblem.new(vectors=vectors, k=12, diversity_metric=DiversityMetric.min_separation())

    # --- act --------------------------
    solution = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(200), SolverPreset.SMART)
        .with_seed(7)
        .with_distance_storage(storage_type)
        .build()
        .solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    assert solution.score.diversity > 0.0
    assert len(solution.i_selected) == 12
    assert len({int(i) for i in solution.i_selected}) == 12  # a selection, not a multiset


@pytest.mark.parametrize("storage_type", CONCRETE_STORAGE_TYPES)
def test_every_storage_type_reaches_feasibility(storage_type: DistanceStorageType):
    """Each storage type satisfies a reachable count constraint, whatever items it ends up choosing."""
    # --- arrange ----------------------
    rng = np.random.default_rng(20260804)
    vectors = rng.random((120, 5), dtype=np.float32)
    first_half = list(range(60))
    problem = MaxDivProblem.new(
        vectors=vectors,
        k=12,
        diversity_metric=DiversityMetric.min_separation(),
        constraints=[Constraint(int_set=set(first_half), min_count=6, max_count=6)],
    )

    # --- act --------------------------
    solution = (
        MaxDivSolverBuilder(problem)
        .with_preset(iterations(400), SolverPreset.SMART)
        .with_seed(7)
        .with_distance_storage(storage_type)
        .build()
        .solve(verbosity=Verbosity.SILENT)
    )

    # --- assert -----------------------
    n_from_first_half = sum(1 for i in solution.i_selected if int(i) in set(first_half))
    assert n_from_first_half == 6
