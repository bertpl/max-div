"""The 16-bit build layer computes a 16-bit distance matrix, from vectors or from distances that exist already.

A 16-bit matrix holds each distance divided by the scale of the matrix, as the bits of a floating-point number in the
format that `_data_matrix` defines.  The scale follows from the largest distance, so each function that builds a matrix
works in 2 passes:

1. find the largest distance;
2. divide each distance by the scale, and write the result to the matrix.

When the matrix is built from vectors, both passes compute every distance, because keeping the float32 distances between
the passes would take twice the memory of the 16-bit matrix.  Each of these functions encodes equal distances to equal
elements, so all of them build the same matrix for the same distances.

Computing distances from vectors and encoding a full float32 matrix run in parallel, or sequentially when
`MAXDIV_PARALLEL_BUILD` is ``"0"``, with the same result.  The other steps always run sequentially.  The loops over the
pairs of vectors cut the columns into blocks, for the reason that `_build` gives.
"""

import numba
import numpy as np
from numpy.typing import NDArray

from max_div._core.jit import lazy_njit

from ._build import BUILD_BLOCK_WIDTH, READONLY_F32_1D, READONLY_F32_2D, parallel_build_enabled
from ._data_matrix import DataMatrix, compute_matrix_scale_16bit, encode_distance_as_uint16
from ._metric import DistanceMetric, _pairwise_distance

WRITABLE_U16_2D = numba.uint16[:, ::1]


# ==================================================================================================
#  Entry points
# ==================================================================================================
def compute_full_matrix_16bit(
    vectors: NDArray[np.float32], metric: DistanceMetric, out: NDArray[np.uint16] | None = None
) -> DataMatrix:
    """Compute the full (n, n) pair-wise distance matrix in 16 bits per distance, exactly symmetric by construction.

    Every distance is computed twice: once to find the scale, and once to write the matrix.

    Args:
        vectors: (n x d ndarray) the user's vectors, in the form that `validate_vector_array_layout` accepts.
        metric: (DistanceMetric) the distance metric to use.
        out: ((n, n) ndarray) buffer to fill, allocated here when not given.

    Returns:
        (DataMatrix) the matrix and its scale; the array is `out` itself whenever one was given.

    Raises:
        ValueError: If a distance is infinite, NaN or negative, because the format can hold none of these.
    """
    preprocessed = metric.preprocess(vectors)
    largest_distance = compute_largest_distance(preprocessed, metric)
    if not 0 <= largest_distance < np.inf:
        raise ValueError(
            f"Distances must be finite and non-negative, but the metric {metric.label} gives {largest_distance} for at "
            "least 1 pair of items. Check your vectors for extremely large values, and your distance function if you "
            "supplied one."
        )
    scale = compute_matrix_scale_16bit(largest_distance)
    n = preprocessed.shape[0]
    out = np.empty((n, n), dtype=np.uint16) if out is None else out
    _fill_matrix_16bit(
        preprocessed,
        *metric.pairwise_distance_args(preprocessed),
        np.int64(BUILD_BLOCK_WIDTH),
        parallel_build_enabled(),
        scale,
        out,
    )
    return DataMatrix(out, scale=scale)


def convert_full_float32_to_full_uint16(
    distances: NDArray[np.float32], out: NDArray[np.uint16] | None = None
) -> DataMatrix:
    """Convert a full (n, n) float32 distance matrix to 16 bits per distance.

    Args:
        distances: ((n, n) ndarray) distances that are finite, non-negative and exactly symmetric, with a zero diagonal.
        out: ((n, n) ndarray) buffer to fill, allocated here when not given.

    Returns:
        (DataMatrix) the matrix and its scale; the array is `out` itself whenever one was given.
    """
    scale = compute_matrix_scale_16bit(distances.max())
    out = np.empty(distances.shape, dtype=np.uint16) if out is None else out
    _encode_full_matrix(distances, parallel_build_enabled(), scale, out)
    return DataMatrix(out, scale=scale)


def convert_condensed_float32_to_full_uint16(
    condensed: NDArray[np.float32], *, n: int, out: NDArray[np.uint16] | None = None
) -> DataMatrix:
    """Convert a condensed float32 distance vector to a full (n, n) matrix with 16 bits per distance.

    Args:
        condensed: ((n*(n-1))//2 ndarray) finite, non-negative condensed distances (scipy layout).
        n: (int) number of items, at least 2.
        out: ((n, n) ndarray) buffer to fill, allocated here when not given.

    Returns:
        (DataMatrix) the matrix and its scale; the array is `out` itself whenever one was given.
    """
    scale = compute_matrix_scale_16bit(condensed.max())
    out = np.empty((n, n), dtype=np.uint16) if out is None else out
    _encode_condensed_into_full_matrix(condensed, np.int64(n), scale, out)
    return DataMatrix(out, scale=scale)


def compute_largest_distance(preprocessed_vectors: NDArray[np.float32], metric: DistanceMetric) -> np.float32:
    """Return the largest distance between 2 items, or an infinite, NaN or negative distance if there is any.

    Args:
        preprocessed_vectors: (n x d ndarray) the vectors as `DistanceMetric.preprocess` returns them for the metric.
        metric: (DistanceMetric) the distance metric to use.
    """
    n = preprocessed_vectors.shape[0]
    largest_distance_by_item = np.zeros(n, dtype=np.float32)
    invalid_distance_by_item = np.zeros(n, dtype=np.float32)
    _find_largest_and_invalid_distances(
        preprocessed_vectors,
        *metric.pairwise_distance_args(preprocessed_vectors),
        np.int64(BUILD_BLOCK_WIDTH),
        parallel_build_enabled(),
        largest_distance_by_item,
        invalid_distance_by_item,
    )
    invalid_distances = invalid_distance_by_item[invalid_distance_by_item != 0]  # NaN differs from 0 too
    if invalid_distances.size > 0:
        return invalid_distances[0]
    else:
        return largest_distance_by_item.max()


# ==================================================================================================
#  Pass 1: the largest distance
# ==================================================================================================
# The functions of both passes that take `is_parallel` are compiled with `parallel=True`, but numba starts its threads
# only when the parallel loop runs, so a sequential build starts none.
@lazy_njit(
    numba.void(
        READONLY_F32_2D,
        numba.int32,
        numba.float64,
        numba.int64,
        numba.boolean,
        numba.float32[::1],
        numba.float32[::1],
    ),
    parallel=True,
    cache=True,
    fastmath={"reassoc", "contract"},
)
def _find_largest_and_invalid_distances(
    vectors: NDArray[np.float32],
    metric_kind: np.int32,
    metric_float_param: np.float64,
    block_width: np.int64,
    is_parallel: bool,
    largest_distance_by_item: NDArray[np.float32],
    invalid_distance_by_item: NDArray[np.float32],
) -> None:
    """Find, for each item i, the largest valid distance to an item j > i, and an invalid distance if there is any.

    A distance is invalid when it is infinite, NaN or negative.  Both output arrays hold zeros on entry, and
    `invalid_distance_by_item` keeps its 0 for an item without an invalid distance.
    """
    n = vectors.shape[0]
    for j_block in range(0, n, block_width):
        j_end = min(j_block + block_width, n)
        if is_parallel:
            for i in numba.prange(j_end):
                _update_largest_and_invalid_distance(
                    vectors,
                    metric_kind,
                    metric_float_param,
                    np.int64(i),  # numba.prange yields i as a uint64
                    max(j_block, np.int64(i) + 1),
                    j_end,
                    largest_distance_by_item,
                    invalid_distance_by_item,
                )
        else:
            for i in range(j_end):
                _update_largest_and_invalid_distance(
                    vectors,
                    metric_kind,
                    metric_float_param,
                    i,
                    max(j_block, i + 1),
                    j_end,
                    largest_distance_by_item,
                    invalid_distance_by_item,
                )


@lazy_njit(
    numba.void(
        READONLY_F32_2D,
        numba.int32,
        numba.float64,
        numba.int64,
        numba.int64,
        numba.int64,
        numba.float32[::1],
        numba.float32[::1],
    ),
    inline="always",
    is_inline_only=True,
    cache=True,
    fastmath={"reassoc", "contract"},
)
def _update_largest_and_invalid_distance(
    vectors: NDArray[np.float32],
    metric_kind: np.int32,
    metric_float_param: np.float64,
    i: int | np.integer,
    j_start: int | np.integer,
    j_end: int | np.integer,
    largest_distance_by_item: NDArray[np.float32],
    invalid_distance_by_item: NDArray[np.float32],
) -> None:
    """Update both outputs of item i with its distances to the items from `j_start` up to `j_end`."""
    largest = largest_distance_by_item[i]
    for j in range(j_start, j_end):
        distance = _pairwise_distance(vectors, metric_kind, metric_float_param, np.int32(i), np.int32(j))
        if distance >= 0 and distance < np.inf:
            largest = max(largest, distance)
        else:
            invalid_distance_by_item[i] = distance
    largest_distance_by_item[i] = largest


# ==================================================================================================
#  Pass 2: writing the matrix
# ==================================================================================================
@lazy_njit(
    numba.void(
        READONLY_F32_2D,
        numba.int32,
        numba.float64,
        numba.int64,
        numba.boolean,
        numba.float32,
        WRITABLE_U16_2D,
    ),
    parallel=True,
    cache=True,
    fastmath={"reassoc", "contract"},
)
def _fill_matrix_16bit(
    vectors: NDArray[np.float32],
    metric_kind: np.int32,
    metric_float_param: np.float64,
    block_width: np.int64,
    is_parallel: bool,
    matrix_scale: np.float32,
    out: NDArray[np.uint16],
) -> None:
    """Fill a full 16-bit distance matrix from vectors; each distance is written to both halves."""
    n = vectors.shape[0]
    for i in range(n):
        out[i, i] = np.uint16(0)
    for j_block in range(0, n, block_width):
        j_end = min(j_block + block_width, n)
        if is_parallel:
            for i in numba.prange(j_end):
                _fill_row_16bit(
                    vectors,
                    metric_kind,
                    metric_float_param,
                    np.int64(i),  # numba.prange yields i as a uint64
                    max(j_block, np.int64(i) + 1),
                    j_end,
                    matrix_scale,
                    out,
                )
        else:
            for i in range(j_end):
                _fill_row_16bit(
                    vectors, metric_kind, metric_float_param, i, max(j_block, i + 1), j_end, matrix_scale, out
                )


@lazy_njit(
    numba.void(
        READONLY_F32_2D,
        numba.int32,
        numba.float64,
        numba.int64,
        numba.int64,
        numba.int64,
        numba.float32,
        WRITABLE_U16_2D,
    ),
    inline="always",
    is_inline_only=True,
    cache=True,
    fastmath={"reassoc", "contract"},
)
def _fill_row_16bit(
    vectors: NDArray[np.float32],
    metric_kind: np.int32,
    metric_float_param: np.float64,
    i: int | np.integer,
    j_start: int | np.integer,
    j_end: int | np.integer,
    matrix_scale: np.float32,
    out: NDArray[np.uint16],
) -> None:
    """Write the distances between item i and the items from `j_start` up to `j_end` to both halves of the matrix."""
    for j in range(j_start, j_end):
        distance = _pairwise_distance(vectors, metric_kind, metric_float_param, np.int32(i), np.int32(j))
        element = encode_distance_as_uint16(distance, matrix_scale)
        out[i, j] = element
        out[j, i] = element


@lazy_njit(numba.void(READONLY_F32_2D, numba.boolean, numba.float32, WRITABLE_U16_2D), parallel=True, cache=True)
def _encode_full_matrix(
    distances: NDArray[np.float32], is_parallel: bool, matrix_scale: np.float32, out: NDArray[np.uint16]
) -> None:
    """Encode every element of a full distance matrix."""
    n = distances.shape[0]
    if is_parallel:
        for i in numba.prange(n):
            for j in range(n):
                out[i, j] = encode_distance_as_uint16(distances[i, j], matrix_scale)
    else:
        for i in range(n):
            for j in range(n):
                out[i, j] = encode_distance_as_uint16(distances[i, j], matrix_scale)


@lazy_njit(numba.void(READONLY_F32_1D, numba.int64, numba.float32, WRITABLE_U16_2D), cache=True)
def _encode_condensed_into_full_matrix(
    condensed: NDArray[np.float32], n: np.int64, matrix_scale: np.float32, out: NDArray[np.uint16]
) -> None:
    """Encode every distance of a condensed vector into both halves of a full matrix, and zero its diagonal."""
    k = np.int64(0)
    for i in range(n):
        out[i, i] = np.uint16(0)
        for j in range(i + 1, n):
            element = encode_distance_as_uint16(condensed[k], matrix_scale)
            k += 1
            out[i, j] = element
            out[j, i] = element
