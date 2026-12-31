import math
import mmap
from typing import Literal

import numpy as np
from numpy.typing import NDArray


def create_page_aligned_array(shape: tuple[int, ...], *, order: Literal["C", "F"] = "C") -> NDArray[np.float64]:
    """Return a zero-filled float64 array that starts at the beginning of a memory page.

    Use it for the input of a linear algebra library whose results must be bit-identical in repeated
    calls: the last bits can depend on the position of the array in memory, and `np.empty` guarantees
    no position.
    """
    n_bytes = math.prod(shape) * np.dtype(np.float64).itemsize
    # an anonymous memory map always starts at a memory page
    return np.ndarray(shape, dtype=np.float64, buffer=mmap.mmap(-1, n_bytes), order=order)
