"""Separation calculations for a full-matrix store.

One of the interchangeable modules in this package — see this package's `__init__` for the pattern and why the
layout is chosen once per tracker rather than tested inside these loops.  Each module defines
the same calculations over the same signatures, differing only in how a distance is read.

numba compiles each function twice, for a matrix with 32 and with 16 bits per distance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np

from max_div._core.jit import lazy_njit
from max_div._core.metrics._distance import (
    DISTANCE_STORE_TYPE,
    DistanceStore,
    get_distance_full_matrix,
    signatures_per_element_type,
)

from ._signatures import (
    ADD_MANY_SIGNATURE,
    ADD_SIGNATURE,
    REMOVE_SIGNATURE,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


@lazy_njit(signatures_per_element_type(ADD_SIGNATURE), cache=True)
def add(sep: NDArray[np.float32], store: DistanceStore, i_added: np.int32) -> None:
    """Update separation of each item wrt selection after adding i_added."""
    for j in range(i_added):
        sep[j] = min(sep[j], get_distance_full_matrix(store, i_added, j))
    for j in range(i_added + 1, store.n):
        sep[j] = min(sep[j], get_distance_full_matrix(store, i_added, j))


@lazy_njit(signatures_per_element_type(ADD_MANY_SIGNATURE), parallel=True, cache=True)
def add_many(sep: NDArray[np.float32], store: DistanceStore, i_added_many: NDArray[np.int32], parallel: bool) -> None:
    """Update separation of each item wrt selection after adding all of i_added_many, in one fused pass.

    `parallel` picks the arm at runtime; `prange` only needs the function compiled with
    `parallel=True`, and the threading layer engages only when the parallel arm runs.
    """
    if parallel:
        for j in numba.prange(store.n):
            nearest = sep[j]
            for i in i_added_many:
                if i != j:
                    # numba.prange yields j as a uint64, and get_distance_full_matrix declares its index parameters as
                    # int64; i comes from an int32 array and converts safely
                    nearest = min(nearest, get_distance_full_matrix(store, i, np.int64(j)))
            sep[j] = nearest
    else:
        for j in range(store.n):
            nearest = sep[j]
            for i in i_added_many:
                if i != j:
                    nearest = min(nearest, get_distance_full_matrix(store, i, j))
            sep[j] = nearest


@lazy_njit(
    signatures_per_element_type(numba.float32(DISTANCE_STORE_TYPE, numba.int64, numba.int32[::1])),
    inline="always",
    is_inline_only=True,
    cache=True,
)
def _nearest_selected(store: DistanceStore, j: int | np.integer, selection: NDArray[np.int32]) -> np.float32:
    """Return the distance from item j to its nearest neighbor within `selection`, or +inf."""
    nearest = np.float32(np.inf)
    for k in selection:
        if k != j:
            nearest = min(nearest, get_distance_full_matrix(store, j, k))
    return nearest


@lazy_njit(signatures_per_element_type(REMOVE_SIGNATURE), cache=True)
def remove(
    sep: NDArray[np.float32],
    store: DistanceStore,
    i_removed: np.int32,
    new_selection: NDArray[np.int32],
) -> None:
    """Update separation of each item wrt selection after removing i_removed.

    An item whose nearest selected neighbor was the removed one has to find a new nearest, which
    is the rescan against `new_selection`; the rest keep the separation they had.
    """
    for j in range(i_removed):
        if get_distance_full_matrix(store, i_removed, j) <= sep[j]:
            sep[j] = _nearest_selected(store, j, new_selection)
    for j in range(i_removed + 1, store.n):
        if get_distance_full_matrix(store, i_removed, j) <= sep[j]:
            sep[j] = _nearest_selected(store, j, new_selection)
