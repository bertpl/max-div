"""Helpers shared by the diversity-contribution tracker tests."""

import numpy as np

from max_div._core.metrics import DistanceMetric
from max_div._core.metrics._distance import DistanceStore, compute_full_matrix_16bit


def selection_args(indices: list[int], n: int) -> tuple[np.ndarray, np.int32]:
    """Build the (selected, n_selected) argument pair of `contribution_wrt_selection` from the selected indices."""
    selected = np.full(n, False, dtype=np.bool)
    selected[indices] = True
    return selected, np.int32(len(indices))


def stores_for(vectors: np.ndarray, metric: DistanceMetric) -> dict[str, DistanceStore]:
    """Return one distance store per layout and element type over the same distances.

    The 16-bit distance store rounds them to 0.025%.
    """
    return {
        "full_matrix": DistanceStore.full_matrix_from_vectors(vectors, metric),
        "full_matrix_16bit": DistanceStore.full_matrix(compute_full_matrix_16bit(vectors, metric)),
        "lazy": DistanceStore.lazy(vectors, metric),
    }
