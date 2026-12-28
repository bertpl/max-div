import numpy as np
import pytest

from max_div._core.metrics._distance import DataMatrix


@pytest.mark.parametrize("dtype, scale", [(np.float32, 1.0), (np.uint16, 1.0), (np.uint16, 2.0**-16)])
def test_a_data_matrix_keeps_its_array_and_its_scale(dtype: type[np.generic], scale: float):
    """A data matrix holds the array itself, not a copy, and accepts each scale that the element type allows."""
    # --- arrange ----------------------
    array = np.zeros((2, 3), dtype=dtype)

    # --- act --------------------------
    data_matrix = DataMatrix(array, np.float32(scale))

    # --- assert -----------------------
    assert data_matrix.array is array
    assert data_matrix.scale == scale


@pytest.mark.parametrize(
    "dtype, scale",
    [
        (np.float32, 2.0),
        (np.uint16, 0.0),
        (np.uint16, -1.0),
        (np.uint16, np.inf),
        (np.uint16, np.nan),
        (np.float64, 1.0),
        (np.float16, 1.0),
    ],
)
def test_a_data_matrix_rejects_an_element_type_and_a_scale_that_do_not_fit(dtype: type[np.generic], scale: float):
    """The error names the element type and the scale that it got."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match=f"got {np.dtype(dtype)} values with a scale of {np.float32(scale)}"):
        DataMatrix(np.zeros((2, 3), dtype=dtype), np.float32(scale))


def test_an_unscaled_data_matrix_has_scale_1():
    """`unscaled` pairs a float32 array with the only scale that it can have."""
    # --- arrange ----------------------
    array = np.ones((2, 2), dtype=np.float32)

    # --- act --------------------------
    data_matrix = DataMatrix.unscaled(array)

    # --- assert -----------------------
    assert data_matrix.array is array
    assert data_matrix.scale == 1
