import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core.metrics import DistanceMetric
from max_div._core.metrics._distance import DataMatrix, DistanceStore, compute_full_matrix_16bit
from max_div._core.solver._diversity_contribution import SeparationTracker
from max_div._core.solver._diversity_contribution._separation import backend_for
from tests._core.metrics._distance.helpers import condensed_distances

from .helpers import selection_args


# ==================================================================================================
#  Fixtures / helpers
# ==================================================================================================
@pytest.fixture
def tracker() -> SeparationTracker:
    vectors = np.array([[0.0], [1.0], [3.0], [6.0], [10.0]], dtype=np.float32)
    store = DistanceStore.full_matrix_from_vectors(vectors, DistanceMetric.l1_manhattan())
    return SeparationTracker(store)


# ==================================================================================================
#  Tests
# ==================================================================================================
def test_construction_fresh(tracker: SeparationTracker):
    """Each item's contribution to the empty selection of a fresh tracker is +inf."""
    # --- arrange ----------------------
    selected, n_selected = selection_args([], 5)

    # --- assert -----------------------
    # empty selection: all contributions +inf
    assert np.all(np.isinf(tracker.contribution_wrt_selection(selected, n_selected)))


def test_add_remove_updates_contribution(tracker: SeparationTracker):
    # --- arrange ----------------------
    selected, n_selected = selection_args([0, 2], 5)

    # --- act --------------------------
    tracker.add(np.int32(0))
    tracker.add(np.int32(2))

    # --- assert -----------------------
    # points [0, 1, 3, 6, 10]; selection {0 (=0.0), 2 (=3.0)}: distance of each point to nearest selected
    np.testing.assert_allclose(tracker.contribution_wrt_selection(selected, n_selected), [3, 1, 3, 3, 7])

    # --- act (remove) -----------------
    tracker.remove(np.int32(2), new_selection=np.array([0], dtype=np.int32))

    # --- assert -----------------------
    selected, n_selected = selection_args([0], 5)
    np.testing.assert_allclose(tracker.contribution_wrt_selection(selected, n_selected), [np.inf, 1, 3, 6, 10])


def test_add_many_remove_many_match_singles(tracker: SeparationTracker):
    # --- arrange ----------------------
    other = SeparationTracker(tracker.store)  # a second tracker over the same store, mutated one point at a time

    # --- act --------------------------
    tracker.add_many(np.array([1, 3, 4], dtype=np.int32))
    other.add(np.int32(1))
    other.add(np.int32(3))
    other.add(np.int32(4))

    tracker.remove_many(np.array([3, 4], dtype=np.int32), new_selection=np.array([1], dtype=np.int32))
    other.remove(np.int32(3), new_selection=np.array([1], dtype=np.int32))
    other.remove(np.int32(4), new_selection=np.array([1], dtype=np.int32))

    # --- assert -----------------------
    selected, n_selected = selection_args([1], 5)
    np.testing.assert_array_equal(
        tracker.contribution_wrt_selection(selected, n_selected),
        other.contribution_wrt_selection(selected, n_selected),
    )


def test_snapshot_stack(tracker: SeparationTracker):
    # --- arrange ----------------------
    tracker.add(np.int32(0))

    # --- act & assert -----------------
    # two nested snapshots: pop the inner one restoring, the outer one keeping
    tracker.push_snapshot()
    tracker.add(np.int32(3))
    selected_inner, n_selected_inner = selection_args([0, 3], 5)
    contribution_inner = tracker.contribution_wrt_selection(selected_inner, n_selected_inner).copy()

    tracker.push_snapshot()
    tracker.add(np.int32(4))
    tracker.pop_snapshot(restore=True)  # restore to the inner snapshot ({0, 3})
    np.testing.assert_array_equal(
        tracker.contribution_wrt_selection(selected_inner, n_selected_inner), contribution_inner
    )

    tracker.pop_snapshot(restore=False)  # keep {0, 3}; the outer snapshot is only discarded
    np.testing.assert_array_equal(
        tracker.contribution_wrt_selection(selected_inner, n_selected_inner), contribution_inner
    )


# ==================================================================================================
#  Kernels
# ==================================================================================================
def test_update_separation_add():
    """Check if update_separation_add correctly updates separation after adding a vector."""

    # --- arrange ----------------------
    vectors = np.array([[0, 0], [3, 4], [1, 0], [0, 2], [1.1, 0]], dtype=np.float32)
    d = condensed_distances(vectors, metric=DistanceMetric.l2_euclidean())
    d_squared = squareform(d)

    # initial separation, assuming vector 0 forms the initial selection
    separation = np.array(
        [
            np.inf,
            d_squared[1, 0],
            d_squared[2, 0],
            d_squared[3, 0],
            d_squared[4, 0],
        ],
        dtype=np.float32,
    )

    i_added = 2  # Adding the vector [1, 0]

    expected_separation = np.array(
        [
            d_squared[0, 2],
            min(d_squared[1, 0], d_squared[1, 2]),
            d_squared[2, 0],
            min(d_squared[3, 0], d_squared[3, 2]),
            min(d_squared[4, 0], d_squared[4, 2]),
        ],
        dtype=np.float32,
    )

    # --- act --------------------------
    store = DistanceStore.full_matrix(DataMatrix(squareform(d), scale=np.float32(1.0)))
    backend_for(store).add(separation, store, np.int32(i_added))

    # --- assert -----------------------
    np.testing.assert_allclose(separation, expected_separation)


def test_update_separation_remove():
    """Check if update_separation_remove correctly updates separation after adding a vector."""

    # --- arrange ----------------------
    vectors = np.array([[0, 0], [3, 4], [1, 0], [0, 2], [1.1, 0]], dtype=np.float32)
    d = condensed_distances(vectors, metric=DistanceMetric.l2_euclidean())
    d_squared = squareform(d)

    # initial separation, assuming vector 0 & 2 form the initial selection
    separation = np.array(
        [
            d_squared[0, 2],
            min(d_squared[1, 0], d_squared[1, 2]),
            d_squared[2, 0],
            min(d_squared[3, 0], d_squared[3, 2]),
            min(d_squared[4, 0], d_squared[4, 2]),
        ],
        dtype=np.float32,
    )

    i_removed = 2  # Removing the vector [1, 0]

    expected_separation = np.array(
        [
            np.inf,
            d_squared[1, 0],
            d_squared[2, 0],
            d_squared[3, 0],
            d_squared[4, 0],
        ],
        dtype=np.float32,
    )

    # --- act --------------------------
    store = DistanceStore.full_matrix(DataMatrix(squareform(d), scale=np.float32(1.0)))
    backend_for(store).remove(separation, store, np.int32(i_removed), np.array([0], dtype=np.int32))

    # --- assert -----------------------
    np.testing.assert_allclose(separation, expected_separation)


# ==================================================================================================
#  Backend equivalence
# ==================================================================================================
# One backend module per storage layout means the same logic exists once per layout, so a fix
# applied to only some of them would pass review looking complete.  These are the guard against that: every
# backend is driven through the same operations and checked against a brute-force recompute,
# which catches a divergent copy and also catches every copy drifting together.
def _stores_for(vectors: np.ndarray, metric: DistanceMetric) -> dict[str, DistanceStore]:
    """One store per layout and element type over the same distances; the 16-bit one rounds them to 0.025%."""
    return {
        "full_matrix": DistanceStore.full_matrix_from_vectors(vectors, metric),
        "full_matrix_16bit": DistanceStore.full_matrix(compute_full_matrix_16bit(vectors, metric)),
        "lazy": DistanceStore.lazy(vectors, metric),
    }


# how far a tracker over each store may be from distances in float32
_RELATIVE_TOLERANCE = {"full_matrix": 1e-5, "full_matrix_16bit": 2.6e-4, "lazy": 1e-5}


def _brute_force_separation(vectors: np.ndarray, metric: DistanceMetric, selection: list[int]) -> np.ndarray:
    """Separation of every item wrt `selection`, computed independently of the backends."""
    n = vectors.shape[0]
    squared = squareform(condensed_distances(vectors, metric)).astype(np.float64)
    expected = np.full(n, np.inf, dtype=np.float64)
    for j in range(n):
        for k in selection:
            if k != j:
                expected[j] = min(expected[j], squared[j, k])
    return expected


@pytest.mark.parametrize("backend", ["full_matrix", "full_matrix_16bit", "lazy"])
@pytest.mark.parametrize("parallel", [False, True])
def test_add_many_fused_matches_sequential_adds(backend: str, parallel: bool):
    """One fused add_many pass must equal the same additions applied one add at a time, exactly."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260831)
    vectors = rng.random((40, 3)).astype(np.float32)
    store = _stores_for(vectors, DistanceMetric.l2_euclidean())[backend]
    fused = SeparationTracker(store)
    sequential = SeparationTracker(store)
    batch = np.array([0, 3, 4, 17, 18, 39], dtype=np.int32)

    # --- act --------------------------
    fused.add_many(batch, parallel=parallel)
    for index in batch:
        sequential.add(index)

    # --- assert -----------------------
    selected, n_selected = selection_args(list(batch), 40)
    np.testing.assert_array_equal(
        fused.contribution_wrt_selection(selected, n_selected),
        sequential.contribution_wrt_selection(selected, n_selected),
    )


def test_add_many_empty_batch_is_noop(tracker: SeparationTracker):
    """An empty batch must leave separations untouched."""

    # --- arrange ----------------------
    tracker.add(np.int32(2))
    selected, n_selected = selection_args([2], 5)
    before = tracker.contribution_wrt_selection(selected, n_selected).copy()

    # --- act --------------------------
    tracker.add_many(np.array([], dtype=np.int32))

    # --- assert -----------------------
    np.testing.assert_array_equal(tracker.contribution_wrt_selection(selected, n_selected), before)


@pytest.mark.parametrize("backend", ["full_matrix", "full_matrix_16bit", "lazy"])
def test_backend_matches_brute_force_over_random_operations(backend: str):
    """Random add/remove sequences must match a brute-force recompute, on every layout."""

    # --- arrange ----------------------
    rng = np.random.default_rng(20260805)
    vectors = rng.random((25, 3)).astype(np.float32)
    store = _stores_for(vectors, DistanceMetric.l2_euclidean())[backend]
    tracker = SeparationTracker(store)
    selection: list[int] = []
    rescans_triggered = 0

    # --- act / assert -----------------
    for _ in range(120):
        must_remove = len(selection) == 25  # nothing left to add once everything is selected
        if selection and (must_remove or rng.random() < 0.4):
            index = int(rng.choice(selection))
            selection.remove(index)
            # a removal whose item was someone's nearest is what exercises the rescan branch
            before = tracker.contribution_wrt_selection(*selection_args([*selection, index], 25)).copy()
            tracker.remove(np.int32(index), new_selection=np.array(selection, dtype=np.int32))
            after = tracker.contribution_wrt_selection(*selection_args(selection, 25))
            rescans_triggered += int(np.any(before != after))
        else:
            index = int(rng.choice([i for i in range(25) if i not in selection]))
            tracker.add(np.int32(index))
            selection.append(index)

        expected = _brute_force_separation(vectors, DistanceMetric.l2_euclidean(), selection)
        actual = tracker.contribution_wrt_selection(*selection_args(selection, 25))
        np.testing.assert_allclose(actual, expected, rtol=_RELATIVE_TOLERANCE[backend], err_msg=f"{backend} diverged")

    assert rescans_triggered > 0, "the rescan branch was never exercised, so this proves little"


def test_reset_returns_to_empty_selection(tracker: SeparationTracker):
    """Reset sets every separation back to +inf, the value for an empty selection."""
    # --- arrange ----------------------
    tracker.add(np.int32(0))
    tracker.add(np.int32(2))
    selected, n_selected = selection_args([], 5)

    # --- act --------------------------
    tracker.reset()

    # --- assert -----------------------
    assert np.all(np.isinf(tracker.contribution_wrt_selection(selected, n_selected)))


@pytest.mark.parametrize("backend", ["full_matrix", "full_matrix_16bit", "lazy"])
def test_remove_trial_matches_remove_on_the_selected_entries(backend: str):
    """The selected-only update agrees with the full update wherever the score reads; elsewhere it may be stale."""
    # --- arrange ----------------------
    rng = np.random.default_rng(20260902)
    vectors = rng.random((60, 3)).astype(np.float32)
    store = _stores_for(vectors, DistanceMetric.l2_euclidean())[backend]
    selection = np.sort(rng.choice(60, size=12, replace=False)).astype(np.int32)
    full, trial = SeparationTracker(store), SeparationTracker(store)
    full.add_many(selection)
    trial.add_many(selection)
    removed = selection[5]
    new_selection = selection[selection != removed]

    # --- act --------------------------
    full.remove(removed, new_selection)
    trial.remove_trial(removed, new_selection)

    # --- assert -----------------------
    mask = np.zeros(60, dtype=bool)
    mask[new_selection] = True
    np.testing.assert_array_equal(
        trial.contribution_wrt_selection(mask, np.int32(11))[new_selection],
        full.contribution_wrt_selection(mask, np.int32(11))[new_selection],
    )
