"""The data matrix layer defines `DataMatrix`: the array that a distance store reads, with the scale of its values.

The array is a full distance matrix or a set of vectors.  `_uint16_distance` defines how an element of a 16-bit
distance matrix represents a distance.
"""

from ._data_matrix import DataMatrix
from ._uint16_distance import (
    compute_matrix_scale_16bit,
    decode_distance_from_uint16,
    encode_distance_as_uint16,
    to_float32_distance,
)

__all__ = [
    "DataMatrix",
    "compute_matrix_scale_16bit",
    "decode_distance_from_uint16",
    "encode_distance_as_uint16",
    "to_float32_distance",
]
