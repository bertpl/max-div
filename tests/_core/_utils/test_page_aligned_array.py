import mmap
from typing import Literal

import numpy as np
import pytest

from max_div._core._utils import create_page_aligned_array


@pytest.mark.parametrize("shape", [(1,), (1001,), (3, 5), (101, 101)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_create_page_aligned_array(shape: tuple[int, ...], order: Literal["C", "F"]):
    """The array starts at a memory page, and has the requested shape and memory order."""
    # --- act --------------------------
    array = create_page_aligned_array(shape, order=order)

    # --- assert -----------------------
    assert array.ctypes.data % mmap.PAGESIZE == 0
    assert array.shape == shape
    assert array.dtype == np.float64
    assert array.flags[f"{order}_CONTIGUOUS"]
    assert array.flags.writeable
