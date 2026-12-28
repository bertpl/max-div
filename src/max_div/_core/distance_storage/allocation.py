"""An allocator decides where each data matrix of a solve is placed in memory.

A data matrix holds the array that a distance store reads: a full distance matrix, or the vectors of
a lazy distance store.  The allocator places that array.  Each data matrix of a solve has a matrix id.

A `DataMatrixProducer` decides what a data matrix contains; the allocator decides only where it
lives: in this process, or in a shared-memory segment that worker processes can read.  There is
one allocator class per placement, and a data matrix producer produces its data matrix the same way
whichever allocator it is given.

A data matrix producer asks an allocator for one of 2 things:

- `allocate` returns an empty, writable buffer that the data matrix producer then fills, for example
  a full distance matrix that is computed straight into its final place.
- `adopt` takes an array that already exists in its final form, for example the user's own vectors,
  and returns the array that a distance store will read from.

The shared-memory allocator keeps the name of the segment that holds each data matrix, by which another
process can find the segment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from max_div._core._utils import create_shared_memory_segment, destroy_shared_memory_segment

from .memory_budget import data_matrix_bytes

if TYPE_CHECKING:
    from multiprocessing.shared_memory import SharedMemory

    from numpy.typing import DTypeLike, NDArray


# ==================================================================================================
#  DataMatrixAllocator
# ==================================================================================================
class DataMatrixAllocator(ABC):
    """A data matrix allocator is the interface through which a data matrix producer places its data matrix."""

    @abstractmethod
    def allocate(self, matrix_id: int, shape: tuple[int, ...], dtype: DTypeLike) -> NDArray:
        """Return an uninitialized, writable buffer for the data matrix with the given id.

        Args:
            matrix_id: the id under which a shared-memory allocator keeps the name of the segment; an
                in-process allocator ignores it.
            shape: the shape of the buffer.
            dtype: the element type of the buffer.
        """

    @abstractmethod
    def adopt(self, matrix_id: int, array: NDArray[np.float32]) -> NDArray[np.float32]:
        """Return the array that a distance store will read for the data matrix with the given id.

        Args:
            matrix_id: the id under which a shared-memory allocator keeps the name of the segment; an
                in-process allocator ignores it.
            array: the data matrix in its final form, which already exists: the user's vectors or
                distances, or vectors preprocessed for a lazy distance store's metric.
        """


# ==================================================================================================
#  InProcessDataMatrixAllocator
# ==================================================================================================
class InProcessDataMatrixAllocator(DataMatrixAllocator):
    """This allocator places data matrices in this process only, so it has no use for their matrix ids."""

    def allocate(self, matrix_id: int, shape: tuple[int, ...], dtype: DTypeLike) -> NDArray:
        """Return a plain numpy array of the given shape and element type."""
        return np.empty(shape, dtype=dtype)

    def adopt(self, matrix_id: int, array: NDArray[np.float32]) -> NDArray[np.float32]:
        """Return the array itself; nothing is copied."""
        return array


# ==================================================================================================
#  SharedMemoryDataMatrixAllocator
# ==================================================================================================
class SharedMemoryDataMatrixAllocator(DataMatrixAllocator):
    """This allocator places each data matrix in a shared-memory segment of its own, which worker processes can read.

    This process creates and owns every segment.  `segment_names` returns the name of each segment by the
    id of the data matrix that it holds.

    Place each matrix id at most once: placing an id again creates a second segment and replaces the
    name of the first, so a worker can no longer find the first segment.

    Closing the allocator destroys every segment that it created, which invalidates every distance
    store that reads one of them, in this process and in every worker process that attached.  Close
    the allocator only after every worker is done.
    """

    def __init__(self) -> None:
        """Start without any segment; segments are created as data matrices are allocated and adopted."""
        self._segments: list[SharedMemory] = []
        self._segment_names: dict[int, str] = {}

    def allocate(self, matrix_id: int, shape: tuple[int, ...], dtype: DTypeLike) -> NDArray:
        """Create a segment sized for the given shape and element type, and return the writable array that views it."""
        return self._create_segment(matrix_id, shape, dtype)

    def adopt(self, matrix_id: int, array: NDArray[np.float32]) -> NDArray[np.float32]:
        """Copy the array into a new segment and return the array that views the segment."""
        buffer = self._create_segment(matrix_id, array.shape, array.dtype)
        buffer[:] = array
        return buffer

    @property
    def segment_names(self) -> dict[int, str]:
        """Return the operating-system name of the segment of every data matrix that was placed, by matrix id.

        The names stay available after `close`.
        """
        return dict(self._segment_names)

    def close(self) -> None:
        """Destroy every segment that this allocator created.

        Every distance store that reads one of those segments becomes invalid, in this process and
        in every worker process that attached; call this only after every worker is done.
        """
        for segment in self._segments:
            destroy_shared_memory_segment(segment)
        self._segments.clear()

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _create_segment(self, matrix_id: int, shape: tuple[int, ...], dtype: DTypeLike) -> NDArray:
        """Create a shared-memory segment for the shape and element type, keep its name, and return its array."""
        segment = create_shared_memory_segment(data_matrix_bytes(shape, dtype))
        self._segments.append(segment)
        self._segment_names[matrix_id] = segment.name
        return np.ndarray(shape, dtype=dtype, buffer=segment.buf)
