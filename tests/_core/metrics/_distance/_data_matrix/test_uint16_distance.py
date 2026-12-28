import math
from collections.abc import Callable

import numba
import numpy as np
import pytest

from max_div._core.metrics._distance._data_matrix import (
    compute_matrix_scale_16bit,
    decode_distance_from_uint16,
    encode_distance_as_uint16,
    to_float32_distance,
)
from max_div._core.metrics._distance._data_matrix._uint16_distance import _overload_to_float32_distance

_SCALE_1 = np.float32(1.0)


def _reference_number(bits: int) -> float:
    """Return the number that 16 bits hold: 5 exponent bits with a bias of 15, then 11 fraction bits."""
    exponent, fraction = divmod(bits, 2**11)
    if exponent == 0:
        return math.ldexp(fraction, -14 - 11)
    else:
        return math.ldexp(2**11 + fraction, exponent - 15 - 11)


# ==================================================================================================
#  compute_matrix_scale_16bit
# ==================================================================================================
@pytest.mark.parametrize(
    "largest_distance, expected_exponent",
    [
        (131_040.0, 0),  # the largest number of the format fits exactly
        (np.nextafter(np.float32(131_040.0), np.float32(np.inf)), 1),
        (65_520.0, -1),
        (1.607, -16),
        (157_786.0, 1),
        (2.4e10, 18),
        (np.finfo(np.float32).max, 112),
        (1e-30, -110),  # the smallest scale
        (0.0, 0),
    ],
)
def test_the_scale_is_the_smallest_power_of_2_that_fits_the_largest_distance(
    largest_distance: float, expected_exponent: int
):
    """The scale brings the largest distance to 131,040 or below, and is never below 2^-110."""
    # --- act --------------------------
    scale = compute_matrix_scale_16bit(np.float32(largest_distance))

    # --- assert -----------------------
    assert isinstance(scale, np.float32)
    assert scale == 2.0**expected_exponent
    assert largest_distance / float(scale) <= 131_040.0


# ==================================================================================================
#  Encoding and decoding
# ==================================================================================================
def test_every_element_decodes_to_the_number_that_its_bits_hold_and_encodes_back():
    """Decoding is exact for all 65,536 elements, and encoding a number of the format returns its element."""
    # --- arrange ----------------------
    elements = np.arange(2**16, dtype=np.uint16)

    # --- act --------------------------
    numbers = [decode_distance_from_uint16(element, _SCALE_1) for element in elements]
    encoded_elements = [encode_distance_as_uint16(np.float32(number), _SCALE_1) for number in numbers]

    # --- assert -----------------------
    assert numbers == [_reference_number(int(element)) for element in elements]
    assert encoded_elements == list(elements)


@pytest.mark.parametrize("scale_exponent", [-110, -55, 0, 1, 18, 111])
def test_encoding_rounds_to_12_significant_bits(scale_exponent: int):
    """A distance down to a billionth of the largest one changes by at most 2^-12 of its value, for every scale."""
    # --- arrange ----------------------
    scale = np.float32(2.0**scale_exponent)
    ratios = np.geomspace(1e-9, 1.0, 500)
    distances = (ratios * 131_040.0 * float(scale)).astype(np.float32)

    # --- act --------------------------
    decoded_distances = np.array(
        [decode_distance_from_uint16(encode_distance_as_uint16(d, scale), scale) for d in distances]
    )

    # --- assert -----------------------
    np.testing.assert_allclose(
        decoded_distances.astype(np.float64), distances.astype(np.float64), rtol=2.0**-12, atol=0.0
    )


@pytest.mark.parametrize(
    "distance, expected_element",
    [(0.0, 0), (-0.0, 0), (1e-6, 34), (2.0**-25, 1), (1e-12, 1), (1e-40, 1)],
)
def test_only_a_distance_of_0_is_encoded_as_0(distance: float, expected_element: int):
    """A distance above 0 that is too small for the format becomes the smallest number above 0."""
    # --- act / assert -----------------
    assert encode_distance_as_uint16(np.float32(distance), _SCALE_1) == expected_element


def _as_compiled_by_a_fastmath_caller(conversion: Callable[..., np.generic]) -> Callable[..., None]:
    """Return a compiled loop that calls a conversion, where the loop's fastmath flags allow reordering.

    numba passes the flags of the loop on to a function that numba compiles for the loop, unless that function sets its
    own.

    The test suite compiles every function of the package on its own before the tests run, so the package's own
    compiled conversion never inherits the flags of the loop.  The loop therefore calls a copy with the same options
    that is not compiled yet.
    """
    options = {name: value for name, value in getattr(conversion, "targetoptions", {}).items() if name != "cache"}
    conversion_copy = numba.njit(**options)(getattr(conversion, "py_func", conversion))

    @numba.njit(fastmath={"reassoc", "contract"})
    def _convert_all(values: np.ndarray, matrix_scale: np.float32, out: np.ndarray) -> None:
        """Convert each value."""
        for i in range(len(values)):
            out[i] = conversion_copy(values[i], matrix_scale)

    return _convert_all


@pytest.mark.parametrize("scale_exponent", [-55, 18, 100])
def test_a_callers_fastmath_flags_do_not_reach_the_conversions(scale_exponent: int):
    """In a caller that allows reordering, the conversions still multiply in the order that stays within float32."""
    # --- arrange ----------------------
    scale = np.float32(2.0**scale_exponent)
    distances = (np.linspace(0.01, 1.0, 64) * 131_040.0 * float(scale)).astype(np.float32)
    elements, decoded_distances = np.empty(64, dtype=np.uint16), np.empty(64, dtype=np.float32)

    # --- act --------------------------
    _as_compiled_by_a_fastmath_caller(encode_distance_as_uint16)(distances, scale, elements)
    _as_compiled_by_a_fastmath_caller(decode_distance_from_uint16)(elements, scale, decoded_distances)

    # --- assert -----------------------
    assert list(elements) == [encode_distance_as_uint16(distance, scale) for distance in distances]
    np.testing.assert_allclose(
        decoded_distances.astype(np.float64), distances.astype(np.float64), rtol=2.0**-12, atol=0.0
    )


# ==================================================================================================
#  to_float32_distance
# ==================================================================================================
@pytest.mark.parametrize(
    "matrix_element, expected_distance",
    [(np.float32(0.1), np.float32(0.1)), (np.uint16(63_905), np.float32(157_760.0))],
    ids=["float32", "uint16"],
)
def test_an_element_is_decoded_only_when_it_is_a_uint16(matrix_element: np.generic, expected_distance: np.float32):
    """The scale of 2 applies to a uint16 element; a float32 element is returned as it is, compiled or not."""
    # --- arrange ----------------------
    scale = np.float32(2.0)
    compiled_conversion = numba.njit(_overload_to_float32_distance(numba.typeof(matrix_element), numba.float32))

    # --- act / assert -----------------
    assert to_float32_distance(matrix_element, scale) == expected_distance
    assert compiled_conversion(matrix_element, scale) == expected_distance
