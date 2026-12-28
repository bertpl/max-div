import numpy as np
import pytest

from max_div._core.distance_storage.memory_budget import (
    data_matrix_bytes,
    total_physical_memory_bytes,
)

GIB = 2**30


@pytest.mark.parametrize(
    "shape, dtype, expected",
    [
        ((1_000, 3), np.float32, 12_000),
        ((1_000, 0), np.float32, 0),
        ((2_000_000, 2_000_000), np.float32, 16 * 10**12),
        ((2_000_000, 2_000_000), np.uint16, 8 * 10**12),
    ],
)
def test_data_matrix_bytes_counts_the_bytes_of_each_element(
    shape: tuple[int, ...], dtype: type[np.generic], expected: int
):
    """The size counts 4 bytes per float32 element and 2 per uint16 element, and does not overflow for a huge matrix."""
    # --- act / assert -----------------
    assert data_matrix_bytes(shape, dtype) == expected


def test_total_physical_memory_bytes_on_this_platform():
    """On every CI platform the stdlib probe must return at least 1 GiB."""

    # --- act --------------------------
    total = total_physical_memory_bytes()

    # --- assert -----------------------
    assert total is not None
    assert total >= 1 * GIB
