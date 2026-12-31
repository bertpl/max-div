import math
import mmap
from typing import Literal

import numpy as np
from numpy.typing import NDArray


def create_page_aligned_array(shape: tuple[int, ...], *, order: Literal["C", "F"] = "C") -> NDArray[np.float64]:
    """Return an uninitialized float64 array that starts at the beginning of a memory page.

    Use it for the input of a linear algebra library whose results must be bit-identical in repeated
    calls: the last bits can depend on the position of the array in memory, and `np.empty` guarantees
    no position.
    """
    n_elements = math.prod(shape)
    itemsize = np.dtype(np.float64).itemsize
    # the extra page leaves room for the whole array after the first page start in the buffer
    buffer = np.empty(n_elements + mmap.PAGESIZE // itemsize, dtype=np.float64)
    start = -buffer.ctypes.data % mmap.PAGESIZE // itemsize
    return buffer[start : start + n_elements].reshape(shape, order=order)
