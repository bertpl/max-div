"""The memory budget sizes a data matrix and probes the machine's total physical RAM."""

import os
from typing import ClassVar

import numpy as np
from numpy.typing import DTypeLike

# AUTO adds a full matrix only if the full matrices of the solve then take at most this fraction of *total*
# physical RAM together.  The matrices that the user chose explicitly count too.
#
# Total is cheap and stable to probe, unlike available memory, which fluctuates and is awkward to read on some
# platforms; the fraction leaves the other half for the machine load the probe deliberately ignores.
#
# Overshooting would page — worse than the foregone speedup — while undershooting only loses the
# full matrix for problems just above the threshold, where the user can pin `FULL_MATRIX` explicitly.
AUTO_MEMORY_FRACTION = 1 / 2

# A solve that allocates full matrices gets a warning when its data matrices together take at least this fraction of
# total physical RAM.  The remaining
# RAM is an estimate of what the operating system and other programs need: when they get less, the operating system
# starts to move memory to disk.
WARNING_MEMORY_FRACTION = 4 / 5


def data_matrix_bytes(shape: tuple[int, ...], dtype: DTypeLike) -> int:
    """Return the size in bytes of a data matrix of the given shape and element type."""
    return int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize


def total_physical_memory_bytes() -> int | None:
    """Return total physical RAM in bytes via the stdlib, or None when it cannot be determined."""
    # --- POSIX ----------------------------------
    try:
        page_count = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if page_count > 0 and page_size > 0:
            return page_count * page_size
    except (ValueError, OSError, AttributeError):
        pass
    # --- Windows --------------------------------
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            # ClassVar: the ctypes protocol reads _fields_ from the class, never per-instance
            _fields_: ClassVar = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # ty: ignore[missing-attribute]
            return int(status.ullTotalPhys)
    except (AttributeError, OSError):
        pass  # ctypes.windll only exists on Windows
    return None
