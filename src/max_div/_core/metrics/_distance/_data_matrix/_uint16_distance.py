"""A 16-bit data matrix holds each distance as an unsigned floating-point number, stored in the 16 bits of a uint16.

The number has 5 exponent bits with a bias of 15, 11 fraction bits and no sign bit, because a distance is never
negative.  Compared with float16, dropping the sign bit gives the fraction 1 bit more, and no exponent is reserved for
infinity and NaN.

float32 has 8 exponent bits with a bias of 127 and 23 fraction bits.  Shifting the 16 bits to the left by 23 - 11 = 12
puts both fields where float32 has them, and leaves an exponent that is too small by 127 - 15 = 112.  A shift and a
multiplication by 2^112 therefore decode a value exactly, without float16 support in the processor or the compiler.
Encoding does the same in reverse, and rounds to 12 significant bits, which changes a value by at most 0.025%.

The largest number of the format is 131,040, so each matrix has 1 scale, a power of 2, that brings its largest distance
to 131,040 or below.  Dividing by a power of 2 rounds nothing.
"""

import math

import numba
import numpy as np
from numba.extending import overload

from max_div._core.jit import lazy_njit

_LARGEST_NUMBER = 131_040.0  # (2 - 2^-11) x 2^16: every bit of the uint16 is set
# With a smaller scale, dividing a distance by the scale could exceed the largest float32 value.
_SMALLEST_SCALE_EXPONENT = -110

_N_SHIFTED_BITS = np.uint32(12)
_HALF_A_STEP = np.uint32(1 << 11)  # half of the lowest bit that remains after the shift, which rounds to the nearest
_FLOAT32_EXPONENT_CORRECTION = np.float32(2.0**112)


def compute_matrix_scale(largest_distance: np.float32) -> np.float32:
    """Return the scale of the 16-bit data matrix whose largest distance is `largest_distance`.

    The scale is the smallest power of 2 with which the largest distance fits in the format, but never below 2^-110.

    Args:
        largest_distance: a finite, non-negative distance; 0 when all distances are 0.
    """
    # frexp returns a mantissa in [0.5, 1) and the exponent of the next power of 2 above the ratio, so a mantissa of
    # 0.5 means that the ratio itself is a power of 2
    mantissa, exponent = math.frexp(float(largest_distance) / _LARGEST_NUMBER)
    if mantissa == 0.5:
        exponent -= 1
    return np.float32(2.0 ** max(exponent, _SMALLEST_SCALE_EXPONENT))


# Both conversions are wrong when they are compiled under a caller's fastmath flags: `reassoc` lets LLVM multiply a small
# distance by 2^-112 before it divides by the scale, and that product is too small for float32, so it becomes 0.  Hence
# these options:
#
# - `fastmath=False`: without it, a function that numba compiles on behalf of a caller inherits the caller's flags;
# - `forceinline`: LLVM inlines the compiled conversion, which keeps its own flags.  `inline="always"` would copy the
#   source into the caller, and compile the copy under the caller's flags.
@lazy_njit(numba.uint16(numba.float32, numba.float32), fastmath=False, forceinline=True, cache=True)
def encode_distance_as_uint16(distance: np.float32, matrix_scale: np.float32) -> np.uint16:
    """Return the element of a 16-bit data matrix that holds a distance; the uint16 holds the bits of a float.

    A distance above 0 never becomes 0: when it is too small for the format, it becomes the smallest number above 0,
    because a distance of 0 would mark 2 different items as duplicates.

    Args:
        distance: a finite, non-negative distance, not larger than the one that the scale was computed for.
        matrix_scale: the scale of the matrix, as `compute_matrix_scale` returns it.
    """
    scaled_distance = np.float32(np.float32(distance / matrix_scale) / _FLOAT32_EXPONENT_CORRECTION)
    float32_bits = np.uint32(scaled_distance.view(np.uint32))
    distance_as_uint16 = np.uint16(np.uint32(float32_bits + _HALF_A_STEP) >> _N_SHIFTED_BITS)
    if distance_as_uint16 == 0 and distance > 0:
        return np.uint16(1)
    else:
        return distance_as_uint16


@lazy_njit(numba.float32(numba.uint16, numba.float32), fastmath=False, forceinline=True, cache=True)
def decode_distance_from_uint16(distance_as_uint16: np.uint16, matrix_scale: np.float32) -> np.float32:
    """Return the distance that an element of a 16-bit data matrix holds; the uint16 holds the bits of a float."""
    float32_bits = np.uint32(np.uint32(distance_as_uint16) << _N_SHIFTED_BITS)
    return np.float32(float32_bits.view(np.float32) * _FLOAT32_EXPONENT_CORRECTION * matrix_scale)


def to_float32_distance(matrix_element: np.float32 | np.uint16, matrix_scale: np.float32) -> np.float32:
    """Return the distance that an element of a data matrix holds: decode a uint16 element, return a float32 one as is.

    numba compiles this function through the overload below, which picks 1 of the 2 cases while it compiles, from the
    element type.  A float32 matrix is therefore read without a test or a multiplication.
    """
    if isinstance(matrix_element, np.uint16):
        return decode_distance_from_uint16(np.uint16(matrix_element), matrix_scale)
    else:
        return np.float32(matrix_element)


# numba requires the parameters here to equal those of the returned lambdas, which cannot carry type hints
@overload(to_float32_distance, inline="always")
def _overload_to_float32_distance(matrix_element, matrix_scale):  # noqa: ANN001, ANN202
    """Return the implementation of `to_float32_distance` that numba compiles for the given numba types."""
    if matrix_element == numba.uint16:
        return lambda matrix_element, matrix_scale: decode_distance_from_uint16(matrix_element, matrix_scale)
    else:
        return lambda matrix_element, matrix_scale: matrix_element  # noqa: ARG005 -- numba requires the same parameters
