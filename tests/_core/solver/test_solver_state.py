import gc
import weakref

import numpy as np
import pytest
from numpy import random

from max_div._core.constraints import Constraint
from max_div._core.distance_storage import AdoptingDataMatrixProducer, InProcessDataMatrixReader
from max_div._core.metrics import DistanceMetric, DiversityMetric, DiversityObjectiveSimple
from max_div._core.metrics._distance import FullMatrixDistanceSpec, VectorDistanceSpec, compute_full_matrix
from max_div._core.solver._diversity_contribution import MeanDistanceTracker, SeparationTracker
from max_div._core.solver._solver_state import Savepoint, SolverState
from tests.helpers import hybrid_objective

from .objectives import TEST_DISTANCE_SPEC, full_matrix_reader, simple_objective, tie_breaker_objectives

# ==================================================================================================
#  Fixtures
# ==================================================================================================
_VECTORS = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32)
_CONSTRAINTS = [
    Constraint(int_set={0, 1, 2, 3}, min_count=1, max_count=2),
    Constraint(int_set={2, 3, 4, 5}, min_count=1, max_count=2),
]


def _new_solver_state(constraints: list[Constraint]) -> SolverState:
    """Build an empty-selection solver state with a geomean-separation objective and the given constraints."""
    return SolverState.new(
        n=_VECTORS.shape[0],
        data_matrix_reader=full_matrix_reader(_VECTORS, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=[
            simple_objective(DiversityMetric.geomean_separation()),
            *tie_breaker_objectives([DiversityMetric.non_zero_separation_frac()]),
        ],
        constraints=constraints,
    )


@pytest.fixture
def new_solver_state() -> SolverState:
    return _new_solver_state(_CONSTRAINTS)


@pytest.fixture
def new_solver_state_unconstrained() -> SolverState:
    return _new_solver_state([])


# ==================================================================================================
#  Tests
# ==================================================================================================
def test_solver_state_properties(new_solver_state, new_solver_state_unconstrained):
    # with constraints
    assert new_solver_state.has_constraints
    assert new_solver_state.k == 3
    assert new_solver_state.m == 2
    assert new_solver_state.n == 6

    assert new_solver_state.score.constraints < 1.0  # constraints present and not all satisfied --> <1.0

    # without constraints
    assert not new_solver_state_unconstrained.has_constraints
    assert new_solver_state_unconstrained.k == 3
    assert new_solver_state_unconstrained.m == 0
    assert new_solver_state_unconstrained.n == 6

    assert new_solver_state_unconstrained.score.constraints == 1.0  # no constraints -> perfect score
    assert new_solver_state_unconstrained.packed_constraints.con_weights.shape == (0,)


def test_solver_state_primary_objective_excludes_the_tie_breakers():
    """The primary objective is the first objective the state was built with."""
    # --- arrange ----------------------
    primary = simple_objective(DiversityMetric.geomean_separation())
    objectives = [primary, *tie_breaker_objectives([DiversityMetric.non_zero_separation_frac()])]

    # --- act --------------------------
    state = SolverState.new(
        n=_VECTORS.shape[0],
        data_matrix_reader=full_matrix_reader(_VECTORS, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=objectives,
        constraints=[],
    )

    # --- assert -----------------------
    assert state.primary_objective is primary


@pytest.mark.parametrize(
    "constraints, expected",
    [
        ([], [1, 2, 4]),
        ([Constraint(int_set={2, 5}, min_count=2, max_count=2)], [1, 4]),  # item 2 is required; item 5 is not selected
    ],
)
def test_selected_not_required_index_array(constraints: list[Constraint], expected: list[int]):
    """The selected items that no constraint requires come back ascending, as a copy of the state's own array."""
    # --- arrange ----------------------
    state = _new_solver_state(constraints)
    state.add_many(np.array([1, 2, 4], dtype=np.int32))

    # --- act --------------------------
    selected_not_required = state.selected_not_required_index_array

    # --- assert -----------------------
    assert selected_not_required.tolist() == expected
    assert not np.shares_memory(selected_not_required, state.selected_index_array)


def test_solver_state_distance_store_raises_for_an_objective_over_several_distances():
    """No single store serves a primary objective over 2 distances, so reading the store raises."""
    # --- arrange ----------------------
    l1, l2 = DistanceMetric.l1_manhattan(), DistanceMetric.l2_euclidean()
    state = SolverState.new(
        n=_VECTORS.shape[0],
        data_matrix_reader=InProcessDataMatrixReader(
            {
                0: AdoptingDataMatrixProducer(compute_full_matrix(_VECTORS, l1)),
                1: AdoptingDataMatrixProducer(compute_full_matrix(_VECTORS, l2)),
            }
        ),
        k=3,
        diversity_objectives=[
            hybrid_objective(
                DiversityObjectiveSimple(
                    DiversityMetric.min_separation(), FullMatrixDistanceSpec(matrix_id=0, label="L1")
                ),
                DiversityObjectiveSimple(
                    DiversityMetric.min_separation(), FullMatrixDistanceSpec(matrix_id=1, label="L2")
                ),
            )
        ],
        constraints=[],
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="several specs"):
        _ = state.distance_store


def test_solver_state_con_weights_reach_the_state():
    """Constraint weights arrive as float64, in constraint order, and survive a copy."""
    # --- arrange ----------------------
    vectors = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32)

    # --- act --------------------------
    state = SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=[simple_objective(DiversityMetric.geomean_separation())],
        constraints=[
            Constraint(int_set={0, 1, 2, 3}, min_count=1, max_count=2, weight=2.5),
            Constraint(int_set={2, 3, 4, 5}, min_count=1, max_count=2),
        ],
    )

    # --- assert -----------------------
    assert state.packed_constraints.con_weights.dtype == np.float64
    assert np.array_equal(state.packed_constraints.con_weights, [2.5, 1.0])


def test_con_bounds_stay_the_same_while_con_values_change(new_solver_state):
    """Adding an item changes `con_values`, which starts as a copy of the bounds that the problem gives."""
    # --- arrange ----------------------
    state = new_solver_state
    con_values_before = state.con_values.copy()

    # --- act --------------------------
    state.add(2)  # item 2 is in both constraints

    # --- assert -----------------------
    assert con_values_before.tolist() == [[1, 2], [1, 2]]
    assert state.con_values.tolist() == [[0, 1], [0, 1]]
    assert state.packed_constraints.con_bounds.tolist() == [[1, 2], [1, 2]]


def test_solver_state_add_remove_validation(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state

    # --- act & assert -----------------
    with pytest.raises(ValueError):
        state.remove(3)  # never added

    with pytest.raises(ValueError):
        state.remove_many(np.array([3, 4], dtype=np.int32))  # never added

    state.add(0)
    with pytest.raises(ValueError):
        state.add(0)  # already selected

    with pytest.raises(ValueError):
        state.add_many(np.array([0, 1], dtype=np.int32))  # 0 is already selected

    state.add(1)  # this should be possible, since validation errors invalidate the entire batch

    state.remove(0)
    with pytest.raises(ValueError):
        state.remove(0)  # already not selected


def test_solver_state_end_to_end(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state

    # --- assert 1 ---------------------
    assert state.selected_index_array.size == 0
    assert state.not_selected_index_array.size == 6
    assert state.score.size < 1.0  # insufficient items selected
    assert state.score.constraints < 1.0  # constraints not satisfied
    assert np.array_equal(state.con_values, state._con_values)
    assert state.n_selected == 0
    assert state.n_not_selected == 6

    # --- act 1 ------------------------
    state.add(0)
    state.add(2)
    state.add(5)

    # --- assert 2 ---------------------
    assert np.array_equal(state.selected_index_array, [0, 2, 5])
    assert np.array_equal(state.not_selected_index_array, [1, 3, 4])
    assert np.allclose(state.full_contribution_array[state.selected_index_array], [2, 2, 3])
    assert state.score.size == 1.0  # correct number of items selected
    assert state.score.constraints == 1.0  # all constraints satisfied
    assert state.score.diversity == pytest.approx((2 * 2 * 3) ** (1 / 3))  # geomean of separations 2, 2, 3
    assert state.n_selected == 3
    assert state.n_not_selected == 3

    # --- act 2 ------------------------
    state.remove(5)
    state.add(4)

    # --- assert 3 ---------------------
    assert np.array_equal(state.selected_index_array, [0, 2, 4])
    assert np.array_equal(state.not_selected_index_array, [1, 3, 5])
    assert np.allclose(state.full_contribution_array[state.selected_index_array], [2, 2, 2])
    assert np.allclose(state.not_selected_contribution_array, [1, 1, 1])
    assert state.score.size == 1.0  # correct number of items selected
    assert state.score.constraints == 1.0  # all constraints satisfied
    assert state.score.diversity == pytest.approx(2.0)  # geomean of separations 2, 2, 2
    assert state.n_selected == 3
    assert state.n_not_selected == 3


def test_savepoint_restores_by_default(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)
    state.add(2)

    # current state so we can compare with state after
    orig_selected_array = state.selected_index_array.copy()
    orig_not_selected_array = state.not_selected_index_array.copy()
    orig_separation_array = state.full_contribution_array[state.selected_index_array].copy()
    orig_con_values = state._con_values.copy()

    # --- act --------------------------
    # the below should be a no-op: the scope is never kept
    with state.savepoint():
        state.add(5)

    # --- assert -----------------------
    assert np.array_equal(state.selected_index_array, orig_selected_array)
    assert np.array_equal(state.not_selected_index_array, orig_not_selected_array)
    assert np.allclose(state.full_contribution_array[state.selected_index_array], orig_separation_array)
    assert np.array_equal(state.con_values, orig_con_values)


def test_savepoint_keep(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)

    # --- act --------------------------
    with state.savepoint() as sp:
        state.add(5)
        sp.keep()

    # --- assert -----------------------
    assert np.array_equal(state.selected_index_array, [0, 5])


def test_savepoint_nesting(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)

    # --- act --------------------------
    # kept outer scope, with one restored and one kept scope nested inside it
    with state.savepoint() as outer:
        state.add(2)
        with state.savepoint():
            state.add(4)  # dropped: this scope is not kept, so its exit restores {0, 2}
        with state.savepoint() as inner:
            state.add(5)
            inner.keep()
        outer.keep()

    # --- assert -----------------------
    assert np.array_equal(state.selected_index_array, [0, 2, 5])


def test_savepoint_restoring_outer_discards_kept_inner(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)

    # --- act --------------------------
    with state.savepoint(), state.savepoint() as inner:
        state.add(5)
        inner.keep()

    # --- assert -----------------------
    # keeping a scope only survives up to its parent; the outer exit restores the state from before it
    assert np.array_equal(state.selected_index_array, [0])


def test_savepoint_exception_restores_and_propagates(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)

    def trial_that_raises() -> None:
        with state.savepoint() as sp:
            state.add(5)
            sp.keep()  # an exception restores even a kept scope
            raise RuntimeError("boom")

    # --- act --------------------------
    with pytest.raises(RuntimeError, match="boom"):
        trial_that_raises()

    # --- assert -----------------------
    assert np.array_equal(state.selected_index_array, [0])


def test_savepoint_restores_cached_score(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)
    score_before = state.score  # cached, clean

    # --- act --------------------------
    with state.savepoint():
        state.add(5)
        _ = state.score

    # --- assert -----------------------
    # the exit restores the score cached at scope entry (by reference; Score is immutable), clean
    assert state._score is score_before
    assert not state._score_dirty


@pytest.mark.parametrize("seed", list(range(1, 100)))
def test_solver_state_consistency_stress_test(new_solver_state, seed: int):
    """Check solver state consistency after a large series of add/remove operations."""

    # --- arrange ----------------------
    state = new_solver_state
    state_ref = _new_solver_state(_CONSTRAINTS)  # a second new state, left untouched until the end
    n_iters = 100

    # --- act --------------------------
    random.seed(seed)
    for it in range(n_iters):
        # every iteration's changes are provisional; roughly half the scopes are kept
        with state.savepoint() as sp:
            # add random number of items
            n_to_add = random.randint(0, len(state.not_selected_index_array) + 1)
            indices_to_select = state.not_selected_index_array.copy()
            random.shuffle(indices_to_select)
            if it % 2 == 0:
                # use add()
                for idx in indices_to_select[:n_to_add]:
                    state.add(idx)
            else:
                # use add_many()
                state.add_many(indices_to_select[:n_to_add])

            # remove random number of items
            n_to_remove = random.randint(0, len(state.selected_index_array) + 1)
            indices_to_remove = state.selected_index_array.copy()
            random.shuffle(indices_to_remove)
            if it % 2 == 0:
                # use remove()
                for idx in indices_to_remove[:n_to_remove]:
                    state.remove(idx)
            else:
                # use remove_many()
                state.remove_many(indices_to_remove[:n_to_remove])

            # keep the scope with some probability
            if random.rand() >= 0.5:
                sp.keep()

    # --- assert -----------------------

    # double check state_ref was not changed
    assert len(state_ref.selected_index_array) == 0
    assert len(state_ref.not_selected_index_array) == state.n

    # sync state_ref with state
    for idx in state.selected_index_array:
        state_ref.add(idx)

    # check if they're the same
    assert np.array_equal(state.selected_index_array, state_ref.selected_index_array)
    assert np.array_equal(state.not_selected_index_array, state_ref.not_selected_index_array)
    assert np.array_equal(state.not_selected_contribution_array, state_ref.not_selected_contribution_array)
    assert np.array_equal(
        state.full_contribution_array[state.selected_index_array],
        state_ref.full_contribution_array[state_ref.selected_index_array],
    )
    assert np.array_equal(state.con_values, state_ref.con_values)

    assert state.score == state_ref.score

    assert state.n_selected == state_ref.n_selected
    assert state.n_not_selected == state_ref.n_not_selected


def test_solver_state_tracker_set_dormancy(new_solver_state):
    """Separation-only metric configurations construct exactly one tracker: dormancy by absence."""
    # --- act --------------------------
    trackers = new_solver_state._contribution_trackers._trackers

    # --- assert -----------------------
    assert len(trackers) == 1
    assert type(trackers[0]) is SeparationTracker
    assert new_solver_state._per_item_contribution_source is trackers[0]


def test_solver_state_tracker_set_mean_distance(new_solver_state):
    """A mean-distance main metric constructs only a MeanDistanceTracker; mixed metrics construct both."""
    # --- arrange ----------------------
    vectors = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    data_matrix_reader = full_matrix_reader(vectors, DistanceMetric.l1_manhattan())

    # --- act --------------------------
    state_pure = SolverState.new(
        n=4,
        data_matrix_reader=data_matrix_reader,
        k=2,
        diversity_objectives=[simple_objective(DiversityMetric.mean_pairwise_distance())],
        constraints=[],
    )
    state_mixed = SolverState.new(
        n=4,
        data_matrix_reader=data_matrix_reader,
        k=2,
        diversity_objectives=[
            simple_objective(DiversityMetric.mean_pairwise_distance()),
            *tie_breaker_objectives([DiversityMetric.non_zero_separation_frac()]),
        ],
        constraints=[],
    )

    # --- assert -----------------------
    assert [type(t) for t in state_pure._contribution_trackers._trackers] == [MeanDistanceTracker]
    assert type(state_pure._per_item_contribution_source) is MeanDistanceTracker
    assert {type(t) for t in state_mixed._contribution_trackers._trackers} == {MeanDistanceTracker, SeparationTracker}
    assert (
        type(state_mixed._per_item_contribution_source) is MeanDistanceTracker
    )  # the primary objective's tracker is the source the strategies read


def test_solver_state_mean_pairwise_distance_score():
    """The diversity score under MEAN_PAIRWISE_DISTANCE equals the brute-force mean over selected pairs."""
    # --- arrange ----------------------
    vectors = np.array([[0.0], [1.0], [3.0], [7.0]], dtype=np.float32)
    state = SolverState.new(
        n=4,
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=[simple_objective(DiversityMetric.mean_pairwise_distance())],
        constraints=[],
    )

    # --- act --------------------------
    state.add_many(np.array([0, 1, 3], dtype=np.int32))  # points 0, 1, 7 -> pair distances 1, 7, 6

    # --- assert -----------------------
    assert state.score.diversity == pytest.approx((1 + 7 + 6) / 3)


def test_unconstrained_state_skips_con_membership(new_solver_state_unconstrained):
    """An unconstrained state allocates no per-item membership and mutates correctly without it."""
    # --- arrange ----------------------
    state = new_solver_state_unconstrained

    # --- assert -----------------------
    assert state.packed_constraints.con_membership is None

    # --- act / assert -----------------
    # every mutation path works without the membership mapping
    state.add(0)
    state.add_many(np.array([1, 2], dtype=np.int32))
    state.remove(1)
    state.remove_many(np.array([2], dtype=np.int32))
    state.reset()
    assert state.n_selected == 0
    assert state.score.constraints == 1.0


# ==================================================================================================
#  Consistency invariant
# ==================================================================================================
def _make_reference_state() -> SolverState:
    """Build a fresh, empty-selection state on a fixed random problem with overlapping constraints."""
    rng = random.default_rng(seed=123)
    vectors = rng.random((30, 3)).astype(np.float32)
    return SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l2_euclidean()),
        k=8,
        diversity_objectives=[
            simple_objective(DiversityMetric.geomean_separation()),
            *tie_breaker_objectives([DiversityMetric.non_zero_separation_frac()]),
        ],
        constraints=[
            Constraint(int_set=set(range(12)), min_count=2, max_count=5),
            Constraint(int_set=set(range(8, 22)), min_count=1, max_count=6),
            Constraint(int_set=set(range(18, 30)), min_count=2, max_count=4),
        ],
    )


def _assert_state_matches_fresh_rebuild(state: SolverState) -> None:
    """Assert score & internals of 'state' exactly match a freshly built state with the same selection."""
    fresh = _make_reference_state()
    selection = state.selected_index_array
    if selection.size > 0:
        fresh.add_many(selection)

    assert state.score == fresh.score
    assert state._n_selected == fresh._n_selected
    assert np.array_equal(state._selected, fresh._selected)
    assert np.array_equal(
        state._per_item_contribution_source._sep_selected, fresh._per_item_contribution_source._sep_selected
    )
    assert np.array_equal(state._con_values, fresh._con_values)


def _apply_savepoint_operation(state: SolverState, operation: str, open_savepoints: list[Savepoint]) -> None:
    """Enter or exit a savepoint on 'state' per 'operation', maintaining the open-savepoint stack.

    Savepoints are entered and exited through their context-manager protocol directly: a random
    walk opens and closes scopes at arbitrary points, which lexical `with` blocks cannot express.
    """
    if operation == "enter_savepoint":
        open_savepoints.append(state.savepoint().__enter__())
    else:
        savepoint = open_savepoints.pop()
        if operation == "exit_keep":
            savepoint.keep()
        savepoint.__exit__(None, None, None)


def _apply_random_operation(state: SolverState, rng: random.Generator, open_savepoints: list[Savepoint]) -> None:
    """Apply one randomly chosen valid operation to 'state', maintaining the open-savepoint stack."""
    selected = state.selected_index_array
    not_selected = state.not_selected_index_array
    operations = ["enter_savepoint"]
    if open_savepoints:
        operations += ["exit_restore", "exit_keep"]
    else:
        # reset and adopt_selection replace the selection wholesale, which the savepoint
        # machinery does not track; the solver only ever calls them outside any open savepoint
        # (reset is rejected inside)
        operations += ["reset", "adopt_selection"]
    if not_selected.size > 0:
        operations += ["add", "add_many"]
    if selected.size > 0:
        operations += ["remove", "remove_many"]

    match rng.choice(operations):
        case ("enter_savepoint" | "exit_restore" | "exit_keep") as operation:
            _apply_savepoint_operation(state, operation, open_savepoints)
        case "reset":
            state.reset()
        case "adopt_selection":
            state.adopt_selection(rng.choice(state.n, size=int(state.k), replace=False).astype(np.int32))
        case operation:
            _apply_mutation_operation(state, operation, rng, selected, not_selected)


def _apply_mutation_operation(
    state: SolverState, operation: str, rng: random.Generator, selected: np.ndarray, not_selected: np.ndarray
) -> None:
    """Apply one incremental add/remove operation to 'state' per 'operation'."""
    match operation:
        case "add":
            state.add(rng.choice(not_selected))
        case "add_many":
            n_add = int(rng.integers(1, min(4, not_selected.size) + 1))
            state.add_many(rng.choice(not_selected, size=n_add, replace=False).astype(np.int32))
        case "remove":
            state.remove(rng.choice(selected))
        case "remove_many":
            n_remove = int(rng.integers(1, min(4, selected.size) + 1))
            state.remove_many(rng.choice(selected, size=n_remove, replace=False).astype(np.int32))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solver_state_consistency_invariant(seed: int):
    """Apply a random operation sequence; after EVERY op, state must equal a fresh rebuild bit-for-bit."""
    # --- arrange ----------------------
    state = _make_reference_state()
    rng = random.default_rng(seed=seed)
    open_savepoints: list[Savepoint] = []

    # --- act & assert -----------------
    for _ in range(60):
        _apply_random_operation(state, rng, open_savepoints)
        _assert_state_matches_fresh_rebuild(state)


def test_solver_state_score_lazy_recompute(new_solver_state):
    # --- arrange ----------------------
    state = new_solver_state
    state.add_many(np.array([0, 2, 4], dtype=np.int32))
    expected_score = state.score

    # --- act --------------------------
    # force the lazy branch: invalidate the cached score and mark it dirty
    state._score = None
    state._score_dirty = True
    observed_score = state.score

    # --- assert -----------------------
    assert observed_score == expected_score  # recomputed on read
    assert not state._score_dirty  # flag cleared by the recompute


# ==================================================================================================
#  Selected-index list
# ==================================================================================================
def _assert_index_list_matches_mask(state: SolverState) -> None:
    """The maintained index list must always equal what deriving it from the mask would give."""
    expected = np.flatnonzero(state._selected).astype(np.int32)
    actual = state.selected_index_array
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_selected_index_list_survives_random_mutation_sequences(seed: int):
    """Long random sequences of every mutation, with nested savepoints kept and rolled back.

    The failure mode this guards is silent: a list that drifts from the mask yields wrong
    selections rather than an error, so the invariant is asserted after every single step
    rather than at the end.
    """
    # --- arrange ----------------------
    n = 40
    vectors = np.arange(n, dtype=np.float32).reshape(n, 1)
    rng = random.default_rng(seed)

    def fresh() -> SolverState:
        return SolverState.new(
            n=n,
            data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
            k=8,
            diversity_objectives=[simple_objective(DiversityMetric.geomean_separation())],
            constraints=[],
        )

    state = fresh()

    # --- act / assert -----------------
    for _ in range(300):
        selected = np.flatnonzero(state._selected).astype(np.int32)
        free = np.flatnonzero(~state._selected).astype(np.int32)
        action = rng.integers(0, 6)
        if action == 0 and free.size:
            state.add(np.int32(rng.choice(free)))
        elif action == 1 and selected.size:
            state.remove(np.int32(rng.choice(selected)))
        elif action == 2 and free.size >= 3:
            state.add_many(np.ascontiguousarray(rng.choice(free, size=3, replace=False), dtype=np.int32))
        elif action == 3 and selected.size >= 3:
            state.remove_many(np.ascontiguousarray(rng.choice(selected, size=3, replace=False), dtype=np.int32))
        elif action == 4 and free.size:
            # a rolled-back trial: the list must come back with the mask
            with state.savepoint():
                state.add(np.int32(rng.choice(free)))
                _assert_index_list_matches_mask(state)
        elif action == 5 and selected.size:
            # a nested trial that is kept at the inner level and discarded at the outer
            with state.savepoint():
                with state.savepoint() as inner:
                    state.remove(np.int32(rng.choice(selected)))
                    inner.keep()
                _assert_index_list_matches_mask(state)
        _assert_index_list_matches_mask(state)


def test_selected_index_array_is_ascending(new_solver_state_unconstrained):
    """Ascending order is what keeps position-based candidate draws unchanged."""
    # --- arrange / act ----------------
    for index in (4, 1, 5, 0):
        new_solver_state_unconstrained.add(np.int32(index))
    new_solver_state_unconstrained.remove(np.int32(1))

    # --- assert -----------------------
    indices = new_solver_state_unconstrained.selected_index_array
    assert indices.tolist() == sorted(indices.tolist())
    assert indices.tolist() == [0, 4, 5]


# ==================================================================================================
#  Adoption
# ==================================================================================================
def _make_adoption_state(
    diversity_metric: DiversityMetric, diversity_tie_breakers: list[DiversityMetric]
) -> SolverState:
    """Build a small constrained state for adoption tests."""
    vectors = np.array([[0.0], [1.0], [3.0], [6.0], [10.0], [15.0], [21.0], [28.0]], dtype=np.float32)
    return SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
        k=4,
        diversity_objectives=[simple_objective(diversity_metric), *tie_breaker_objectives(diversity_tie_breakers)],
        constraints=[
            Constraint(int_set={0, 1, 2, 3}, min_count=1, max_count=3),
            Constraint(int_set={4, 5, 6, 7}, min_count=1, max_count=3),
        ],
    )


def _assert_state_matches_reference(state: SolverState, reference: SolverState) -> None:
    """Assert `state` is indistinguishable from `reference`, a fresh state holding the same selection."""
    assert np.array_equal(state.selected_index_array, reference.selected_index_array)
    assert state.n_selected == reference.n_selected
    assert np.array_equal(state.con_values, reference.con_values)
    assert state.score.as_tuple() == pytest.approx(reference.score.as_tuple())
    np.testing.assert_allclose(state.full_contribution_array, reference.full_contribution_array, rtol=1e-6, atol=1e-6)


_METRIC_CONFIGS = [
    (DiversityMetric.geomean_separation(), [DiversityMetric.non_zero_separation_frac()]),  # separation tracker only
    (DiversityMetric.mean_pairwise_distance(), []),  # mean-distance tracker only
    (DiversityMetric.min_separation(), [DiversityMetric.mean_pairwise_distance()]),  # both tracker families
]


def test_reset_returns_the_state_to_empty():
    """A reset state is indistinguishable from a freshly built one, and stays fully usable."""
    # --- arrange ----------------------
    state = _make_adoption_state(DiversityMetric.min_separation(), [DiversityMetric.mean_pairwise_distance()])
    state.add_many(np.array([0, 2, 4, 6], dtype=np.int32))
    reference = _make_adoption_state(DiversityMetric.min_separation(), [DiversityMetric.mean_pairwise_distance()])

    # --- act --------------------------
    state.reset()

    # --- assert -----------------------
    _assert_state_matches_reference(state, reference)
    state.add(np.int32(1))  # the reset state accepts mutations as usual
    assert state.selected_index_array.tolist() == [1]


def test_reset_inside_a_savepoint_is_rejected():
    """A reset cannot be provisional, so an open savepoint rejects it."""
    # --- arrange ----------------------
    state = _make_adoption_state(DiversityMetric.geomean_separation(), [])
    state.add_many(np.array([0, 1], dtype=np.int32))

    # --- act & assert -----------------
    with state.savepoint(), pytest.raises(RuntimeError):
        state.reset()
    assert state.selected_index_array.tolist() == [0, 1]


@pytest.mark.parametrize("diversity_metric, tie_breakers", _METRIC_CONFIGS)
@pytest.mark.parametrize(
    "start, target",
    [
        ([0, 2, 4, 6], [0, 2, 4, 7]),  # small diff -> diff route
        ([0, 1, 2, 3], [4, 5, 6, 7]),  # disjoint -> rebuild route
        ([], [1, 3, 5, 7]),  # from empty -> diff route (adds only)
        ([0, 2, 4, 6], []),  # to empty -> rebuild route
        ([1, 3, 5, 7], [1, 3, 5, 7]),  # identical -> no-op diff
        ([0, 1, 2], [2, 4, 5, 6, 7]),  # different sizes, low overlap -> rebuild route
    ],
)
def test_adopt_selection_matches_fresh_state(diversity_metric, tie_breakers, start, target):
    """Adopting a selection must be indistinguishable from having built it directly, on either route."""
    # --- arrange ----------------------
    state = _make_adoption_state(diversity_metric, tie_breakers)
    state.add_many(np.array(start, dtype=np.int32))
    reference = _make_adoption_state(diversity_metric, tie_breakers)
    reference.add_many(np.array(target, dtype=np.int32))

    # --- act --------------------------
    state.adopt_selection(np.array(target, dtype=np.int32))

    # --- assert -----------------------
    _assert_state_matches_reference(state, reference)


def test_adopt_selection_accepts_unordered_input():
    """Adoption sorts its input itself; the caller's ordering carries no meaning."""
    # --- arrange ----------------------
    state = _make_adoption_state(DiversityMetric.geomean_separation(), [])
    reference = _make_adoption_state(DiversityMetric.geomean_separation(), [])
    reference.add_many(np.array([1, 4, 6], dtype=np.int32))

    # --- act --------------------------
    state.adopt_selection(np.array([6, 1, 4], dtype=np.int32))

    # --- assert -----------------------
    _assert_state_matches_reference(state, reference)


def test_adopt_selection_state_remains_fully_usable():
    """After adoption the state supports mutators and savepoints as usual."""
    # --- arrange ----------------------
    state = _make_adoption_state(DiversityMetric.min_separation(), [DiversityMetric.mean_pairwise_distance()])
    state.add_many(np.array([0, 1, 2, 3], dtype=np.int32))

    # --- act --------------------------
    state.adopt_selection(np.array([4, 5, 6, 7], dtype=np.int32))  # rebuild route
    score_after_adopt = state.score.as_tuple()
    with state.savepoint():
        state.remove(np.int32(4))
        state.add(np.int32(0))
    state.adopt_selection(np.array([4, 5, 6, 0], dtype=np.int32))  # diff route

    # --- assert -----------------------
    assert score_after_adopt != state.score.as_tuple()
    assert state.selected_index_array.tolist() == [0, 4, 5, 6]


def test_adopt_selection_validation():
    """Duplicate, out-of-range, and savepoint-open calls are rejected without touching the state."""
    # --- arrange ----------------------
    state = _make_adoption_state(DiversityMetric.geomean_separation(), [])
    state.add_many(np.array([0, 1], dtype=np.int32))

    # --- act & assert -----------------
    with pytest.raises(ValueError):
        state.adopt_selection(np.array([1, 1, 2], dtype=np.int32))  # duplicates
    with pytest.raises(ValueError):
        state.adopt_selection(np.array([-1, 2], dtype=np.int32))  # negative index
    with pytest.raises(ValueError):
        state.adopt_selection(np.array([2, 8], dtype=np.int32))  # index >= n
    with state.savepoint(), pytest.raises(RuntimeError):
        state.adopt_selection(np.array([2, 3], dtype=np.int32))  # open savepoint
    assert state.selected_index_array.tolist() == [0, 1]  # untouched by the rejected calls


def test_top_not_selected_contributions_returns_top_items(new_solver_state_unconstrained):
    """The pool query returns the highest-contribution not-selected items, indices and values aligned."""
    # --- arrange ----------------------
    state = new_solver_state_unconstrained
    state.add_many(np.array([0, 1], dtype=np.int32))

    # --- act --------------------------
    indices, values = state.top_not_selected_contributions(3)

    # --- assert -----------------------
    full = state.full_contribution_array
    assert not np.isin(indices, state.selected_index_array).any()
    np.testing.assert_array_equal(values, full[indices])
    not_selected = np.setdiff1d(np.arange(state.n), state.selected_index_array)
    expected_top = np.sort(full[not_selected])[-3:]
    np.testing.assert_array_equal(np.sort(values), expected_top)


def test_distance_store_property_exposes_the_trackers_store(new_solver_state_unconstrained):
    """distance_store returns the store the main tracker reads."""
    assert new_solver_state_unconstrained.distance_store.n == new_solver_state_unconstrained.n


# ==================================================================================================
#  Trial removal
# ==================================================================================================
def _state_over(vectors: np.ndarray, layout: str, diversity_metric: DiversityMetric, k: int) -> SolverState:
    """Build an unconstrained state over `vectors` with the given store layout and diversity metric."""
    metric = DistanceMetric.l2_euclidean()
    if layout == "full_matrix":
        data_matrix_reader = full_matrix_reader(vectors, metric)
        distance_spec = TEST_DISTANCE_SPEC
    else:
        data_matrix_reader = InProcessDataMatrixReader({0: AdoptingDataMatrixProducer(vectors)})
        distance_spec = VectorDistanceSpec(matrix_id=0, metric=metric, is_matrix_preprocessed=True)
    return SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=data_matrix_reader,
        k=k,
        diversity_objectives=[DiversityObjectiveSimple(diversity_metric, distance_spec)],
        constraints=[],
    )


@pytest.mark.parametrize("layout", ["full_matrix", "lazy"])
@pytest.mark.parametrize(
    "diversity_metric",
    [DiversityMetric.min_separation(), DiversityMetric.geomean_separation(), DiversityMetric.mean_pairwise_distance()],
)
def test_score_after_removal_equals_the_score_of_a_real_removal(layout: str, diversity_metric: DiversityMetric):
    """The returned score equals the score after a real removal, and the state is left as it was."""
    # --- arrange ----------------------
    rng = random.default_rng(20260902)
    vectors = rng.random((80, 3)).astype(np.float32)
    state = _state_over(vectors, layout, diversity_metric, k=10)
    state.add_many(np.sort(rng.choice(80, size=10, replace=False)).astype(np.int32))
    score_before = state.score
    contributions_before = state.full_contribution_array.copy()

    # --- act / assert -----------------
    for index in state.selected_index_array.copy():
        with state.savepoint():
            state.remove(index)
            expected = state.score.as_tuple()
        assert state.score_after_removal(index).as_tuple() == expected
        assert index in state.selected_index_array
    assert state.score.as_tuple() == score_before.as_tuple()
    np.testing.assert_array_equal(state.full_contribution_array, contributions_before)


def test_score_after_removal_accounts_for_constraints(new_solver_state):
    """On a constrained state the returned score reflects the removal, and the constraint counts come back."""
    # --- arrange ----------------------
    state = new_solver_state
    state.add_many(np.array([0, 3, 5], dtype=np.int32))
    con_values_before = state.con_values.copy()
    with state.savepoint():
        state.remove(3)
        expected = state.score.as_tuple()

    # --- act --------------------------
    actual = state.score_after_removal(3).as_tuple()

    # --- assert -----------------------
    assert actual == expected
    assert actual != state.score.as_tuple()
    np.testing.assert_array_equal(state.con_values, con_values_before)


def test_score_after_removal_rejects_an_unselected_item(new_solver_state_unconstrained):
    """Only a selected item can be scored as removed; a rejected call leaves the state untouched."""
    # --- arrange ----------------------
    state = new_solver_state_unconstrained
    state.add_many(np.array([0, 2], dtype=np.int32))

    # --- act / assert -----------------
    with pytest.raises(ValueError, match="not selected"):
        state.score_after_removal(4)
    assert state.selected_index_array.tolist() == [0, 2]
    with state.savepoint():  # the snapshot stack is still balanced
        state.add(4)
    assert state.selected_index_array.tolist() == [0, 2]


# ==================================================================================================
#  Savepoint release
# ==================================================================================================
def _make_standalone_state() -> SolverState:
    """Build a state held by nothing but the caller, so its lifetime can be observed."""
    vectors = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32)
    return SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=[simple_objective(DiversityMetric.geomean_separation())],
        constraints=[],
    )


def test_savepoint_release_leaves_state_reference_counted():
    """A released state is freed without the cyclic collector, so its distance matrix goes with it."""
    # --- arrange ----------------------
    state = _make_standalone_state()
    with state.savepoint():
        state.add(0)
    weak_state = weakref.ref(state)

    # --- act --------------------------
    state.release_savepoints()
    gc.disable()
    try:
        del state
        collected_without_gc = weak_state() is None
    finally:
        gc.enable()

    # --- assert -----------------------
    assert collected_without_gc


def test_savepoint_without_release_needs_cyclic_collector():
    """The scope object and the state hold each other, so only a cyclic collection frees the state."""
    # --- arrange ----------------------
    state = _make_standalone_state()
    with state.savepoint():
        state.add(0)
    weak_state = weakref.ref(state)

    # --- act --------------------------
    gc.disable()
    try:
        del state
        alive_without_gc = weak_state() is not None
    finally:
        gc.enable()
    gc.collect()

    # --- assert -----------------------
    assert alive_without_gc
    assert weak_state() is None


def test_savepoint_release_leaves_state_usable(new_solver_state):
    """The scope objects rebuild on demand, so a released state still scopes and restores correctly."""
    # --- arrange ----------------------
    state = new_solver_state
    state.add(0)
    state.release_savepoints()

    # --- act --------------------------
    with state.savepoint():
        state.add(5)

    # --- assert -----------------------
    assert state.selected_index_array.tolist() == [0]


def test_savepoint_release_inside_an_open_scope_is_rejected(new_solver_state):
    """Releasing under an open scope would break that scope's exit, so it is refused up front."""
    # --- arrange ----------------------
    state = new_solver_state

    # --- act / assert -----------------
    with state.savepoint(), pytest.raises(RuntimeError, match="scope\\(s\\) are open"):
        state.release_savepoints()
