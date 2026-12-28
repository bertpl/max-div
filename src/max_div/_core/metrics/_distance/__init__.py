"""Pairwise distances: what they mean, how they are computed, and where they are kept.

Each layer depends only on the ones before it:

- `_metric` defines the distances themselves.
- `_data_matrix` defines `DataMatrix`: an array of distances or vectors, together with its scale, the factor that
  converts the array's values to the actual ones.
- `_build` turns vectors into a distance matrix.
- `_store` holds that data and reads it back.
- `_spec` identifies the data matrix of a set of distances (a full distance matrix or a set of vectors), and
  builds the distance store over that matrix.
"""

from ._build import compute_full_matrix, expand_condensed
from ._data_matrix import DataMatrix
from ._metric import NO_FLOAT_PARAM, DistanceMetric
from ._spec import DataMatrixReader, DistanceSpec, FullMatrixDistanceSpec, VectorDistanceSpec
from ._store import (
    DISTANCE_STORE_TYPE,
    KIND_FULL_MATRIX,
    KIND_LAZY,
    DistanceStore,
    get_distance,
    get_distance_full_matrix,
    get_distance_lazy,
)
