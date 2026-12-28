"""A store holds a problem's pairwise distances read-only, in whichever layout it was built for.

A namedtuple of numpy arrays and scalars, so it crosses the njit boundary without object-mode;
fields a backend does not use hold zero-length arrays.  Which field carries the distances is what
`kind` selects, and `_reads` is the only place that knows how to index each one.

A lazy store holds the vectors as `DistanceMetric.preprocess` returns them for the metric that it was built for,
so only metrics with the same preprocessing may share it.
"""

from typing import NamedTuple

import numba
import numpy as np
from numba.core.typing import Signature
from numpy.typing import NDArray

from max_div._core.metrics._distance._build import compute_full_matrix, expand_condensed
from max_div._core.metrics._distance._data_matrix import DataMatrix
from max_div._core.metrics._distance._metric import (
    NO_FLOAT_PARAM,
    DistanceMetric,
    validate_vector_array_layout,
)

# ==================================================================================================
#  DistanceStore
# ==================================================================================================
# Backend selector values for DistanceStore.kind.
KIND_LAZY = np.int32(0)
KIND_FULL_MATRIX = np.int32(1)

# One shared placeholder fills the fields a backend does not use, so empty stores cost nothing.  It is
# read-only because every store of a given backend hands out the same object, and because it makes every
# field of DISTANCE_STORE_TYPE read-only.
_EMPTY_2D = np.empty((0, 0), dtype=np.float32)
_EMPTY_2D.flags.writeable = False


def _readonly(array: NDArray) -> NDArray:
    """Return a view of `array` that cannot be written through, sharing its memory."""
    view = array.view()
    view.flags.writeable = False
    return view


class DistanceStore(NamedTuple):
    """A DistanceStore holds the pairwise distances of n items read-only, and can be passed into compiled functions.

    Which field holds the distances is determined by `kind`; unused fields are zero-length
    arrays.  Instances are immutable by construction — compiled functions can only read, and copies of
    consuming objects can safely share one store.  Create instances via the factory methods,
    one per backend.

    The factories hold their array as a read-only *view* of what they were given: a store shares
    memory with its source, and nothing can write through the store itself.
    """

    kind: np.int32
    n: np.int32
    preprocessed_vectors: NDArray[np.float32]  # (n, d) the vectors as preprocessed for the metric, KIND_LAZY
    metric_kind: np.int32  # pairwise distance function selector, KIND_LAZY only
    metric_float_param: np.float64  # `DistanceMetric.float_param`, KIND_LAZY only
    matrix_scale: np.float32  # `DataMatrix.scale` of `matrix`, KIND_FULL_MATRIX only
    # (n, n) full distance matrix (exactly symmetric), KIND_FULL_MATRIX; read an element with `to_float32_distance`.
    #
    # `matrix` must stay the last field.  numba 0.60 caches the type of an argument under a key that names the fields in
    # order, and loses the first 40 bytes of a longer key.  With `matrix` among those, 2 stores that differ only in its
    # element type get the same key, and numba rejects the second one.
    matrix: NDArray[np.float32] | NDArray[np.uint16]

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def lazy(cls, preprocessed_vectors: NDArray[np.float32], metric: DistanceMetric) -> "DistanceStore":
        """Return a DistanceStore computing distances on demand from vectors already preprocessed for the metric.

        The store adopts the array as a read-only view, without copying, so a store over a shared
        segment reads the segment's own bytes.  Preprocessing the user's vectors for the metric is the
        caller's job (`lazy_from_vectors` preprocesses, then calls `lazy`).

        Args:
            preprocessed_vectors: (n x d ndarray) the vectors as `DistanceMetric.preprocess` returns them for
                the metric.
            metric: (DistanceMetric) the distance metric the store computes.
        """
        validate_vector_array_layout(preprocessed_vectors)
        metric_kind, metric_float_param = metric.pairwise_distance_args(preprocessed_vectors)
        return cls(
            kind=KIND_LAZY,
            n=np.int32(preprocessed_vectors.shape[0]),
            matrix=_EMPTY_2D,
            matrix_scale=np.float32(1.0),
            preprocessed_vectors=_readonly(preprocessed_vectors),
            metric_kind=metric_kind,
            metric_float_param=metric_float_param,
        )

    @classmethod
    def lazy_from_vectors(cls, vectors: NDArray[np.float32], metric: DistanceMetric) -> "DistanceStore":
        """Return a lazy DistanceStore over the user's vectors, preprocessed for the metric first."""
        return cls.lazy(metric.preprocess(vectors), metric)

    @classmethod
    def full_matrix(cls, data_matrix: DataMatrix) -> "DistanceStore":
        """Return a DistanceStore reading from a full (n, n) distance matrix, with 32 or 16 bits per distance.

        The array must be C-contiguous, and exactly symmetric with a zero diagonal — compiled functions
        read whichever of (i, j)/(j, i) suits their access pattern, so the 2 halves must be bit-equal.
        A caller that cannot guarantee this symmetry must repair or validate the matrix before it calls
        this method.
        """
        return cls(
            kind=KIND_FULL_MATRIX,
            n=np.int32(data_matrix.array.shape[0]),
            matrix=_readonly(data_matrix.array),
            matrix_scale=data_matrix.scale,
            preprocessed_vectors=_EMPTY_2D,
            metric_kind=np.int32(0),
            metric_float_param=np.float64(NO_FLOAT_PARAM),
        )

    @classmethod
    def full_matrix_from_vectors(cls, vectors: NDArray[np.float32], metric: DistanceMetric) -> "DistanceStore":
        """Return a full-matrix DistanceStore computed from the user's vectors.

        Each pair is computed once through the same pair arithmetic the lazy reads use, and written
        to both halves — so values are bit-equal across backends and symmetry is structural.

        Args:
            vectors: (n x d ndarray) the user's vectors, in the form `validate_vector_array_layout` accepts.
            metric: (DistanceMetric) the distance metric to use.
        """
        return cls.full_matrix(DataMatrix(compute_full_matrix(vectors, metric), scale=np.float32(1.0)))

    @classmethod
    def full_matrix_from_condensed(cls, condensed: NDArray[np.float32], n: int) -> "DistanceStore":
        """Return a full-matrix DistanceStore expanded from a condensed distance vector (scipy layout).

        Each condensed value is written to both halves, so the matrix is exactly symmetric and
        bit-equal to the condensed source.

        Args:
            condensed: ((n*(n-1))//2 ndarray) condensed pairwise distances, float32 C-contiguous.
            n: (int) number of items.
        """
        return cls.full_matrix(DataMatrix(expand_condensed(condensed, n), scale=np.float32(1.0)))


# A DistanceStore has 1 of 2 numba types: one for a store over a 16-bit full matrix, and one for every other store.
# They differ only in the element type of `matrix`.
#
# Signature strings cannot spell a namedtuple type, so functions taking a store use signature *objects* built from these
# constants.
#
# Their arrays are typed read-only so that stores reading shared memory type-check: numba converts a
# writable array to a read-only parameter but never the reverse, so a writable type here would
# reject them, which would force the views into a segment that several processes read to be writable.
DISTANCE_STORE_TYPE = numba.typeof(DistanceStore.full_matrix(DataMatrix(_EMPTY_2D, scale=np.float32(1.0))))
DISTANCE_STORE_TYPE_16BIT = numba.typeof(
    DistanceStore.full_matrix(DataMatrix(np.empty((0, 0), dtype=np.uint16), scale=np.float32(1.0)))
)


# ==================================================================================================
#  Helpers
# ==================================================================================================
def signatures_per_element_type(signature: Signature) -> list[Signature]:
    """Return the signatures of a function that reads a full matrix: one for 32-bit and one for 16-bit elements.

    numba compiles the function once per signature, so its loops hold no test of the element type.

    Args:
        signature: the signature for 32-bit elements, which takes a `DISTANCE_STORE_TYPE`; the returned signature for
            16-bit elements takes a `DISTANCE_STORE_TYPE_16BIT` in the same position.
    """
    args_16bit = tuple(DISTANCE_STORE_TYPE_16BIT if arg == DISTANCE_STORE_TYPE else arg for arg in signature.args)
    return [signature, signature.replace(args=args_16bit)]
