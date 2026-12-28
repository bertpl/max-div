"""Pairwise distances: what they mean, how they are computed, and where they are kept.

Each layer depends only on the ones before it:

- `_metric` defines the distances themselves.
- `_data_matrix` defines `DataMatrix`: an array of distances or vectors, together with its scale, the factor that
  converts the array's values to the actual ones.
- `_build` turns vectors into a distance matrix.
- `_build_16bit` builds a distance matrix with 16 bits per distance, from vectors or from existing distances.
- `_store` holds that data and reads it back.
- `_spec` identifies the data matrix of a set of distances (a full distance matrix or a set of vectors), and
  builds the distance store over that matrix.
"""

from ._build import compute_full_matrix, expand_condensed
from ._build_16bit import (
    compute_full_matrix_16bit,
    convert_condensed_float32_to_full_uint16,
    convert_full_float32_to_full_uint16,
)
from ._data_matrix import DataMatrix, decode_distance_from_uint16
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
    signatures_per_element_type,
)
