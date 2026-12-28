"""A data matrix publisher produces the data matrices of a parallel solve in shared memory, for its worker processes.

The parent process of a parallel solve owns the shared-memory segments, and each worker reads them:

- `SharedMemoryDataMatrixPublisher` produces each data matrix in a shared-memory segment of its own,
  through `SharedMemoryDataMatrixAllocator`, and returns the `PublishedDataMatrixRecords` that
  locate the segments.
- A worker process receives those records as an ordinary pickled argument and reads the data
  matrices through a `SharedMemoryDataMatrixReader`.

A distance store over a shared-memory segment is an ordinary `DistanceStore`: the trackers and the
compiled functions downstream cannot tell it from one over a plain array.

The segment mechanics, and the lifetime rules that every user of a segment must follow, live in
`max_div._core._utils._shared_memory_segment`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from max_div._core.metrics._distance import DataMatrix

from .allocation import SharedMemoryDataMatrixAllocator
from .data_matrix_producer import DataMatrixProducer

if TYPE_CHECKING:
    from collections.abc import Mapping
    from multiprocessing.shared_memory import SharedMemory


# ==================================================================================================
#  SharedMemoryDataMatrixPublisher
# ==================================================================================================
class SharedMemoryDataMatrixPublisher:
    """A shared-memory data matrix publisher produces a solve's data matrices in shared memory for a `with` block.

    Entering the block produces every data matrix in a shared-memory segment of its own and returns
    the records that locate the segments.  Leaving the block destroys the segments, which invalidates
    every distance store that reads one of them, in this process and in every worker; leave the block
    only after every worker is done.
    """

    def __init__(self, producers: Mapping[int, DataMatrixProducer]) -> None:
        """Keep the producers; the data matrices are produced when the block is entered."""
        self._producers = producers
        self._allocator = SharedMemoryDataMatrixAllocator()

    def __enter__(self) -> PublishedDataMatrixRecords:
        """Produce every data matrix in shared memory and return the records that locate them.

        If a producer raises, the segments created before it are destroyed and the exception propagates.
        """
        try:
            data_matrices = DataMatrixProducer.produce_all(self._producers, self._allocator)
            segment_names = self._allocator.segment_names
            return PublishedDataMatrixRecords(
                {
                    matrix_id: PublishedDataMatrixRecord.from_data_matrix(data_matrix, segment_names[matrix_id])
                    for matrix_id, data_matrix in data_matrices.items()
                }
            )
        except BaseException:
            self._allocator.close()
            raise

    def __exit__(self, *exc_info: object) -> None:
        """Destroy every segment that this publisher created."""
        self._allocator.close()


# ==================================================================================================
#  Published data matrix records
# ==================================================================================================
class PublishedDataMatrixRecord(NamedTuple):
    """A published data matrix record says which shared-memory segment holds one data matrix, and how to read it."""

    segment_name: str  # the operating-system name of the segment, which is how another process finds it
    shape: tuple[int, ...]  # the shape of the array in the segment; its first axis is the item count
    dtype: np.dtype
    scale: np.float32  # the scale of the data matrix, as `DataMatrix` defines it

    def data_matrix_over(self, segment: SharedMemory) -> DataMatrix:
        """Return the data matrix that the segment's bytes hold, without copying them.

        Use the data matrix only while the segment is open: reading it after the segment is closed crashes the
        process, and nothing is raised.
        """
        return DataMatrix(np.ndarray(self.shape, dtype=self.dtype, buffer=segment.buf), scale=self.scale)

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def from_data_matrix(cls, data_matrix: DataMatrix, segment_name: str) -> PublishedDataMatrixRecord:
        """Return the record of a data matrix whose array views the segment with the given name."""
        return cls(
            segment_name=segment_name,
            shape=data_matrix.array.shape,
            dtype=data_matrix.array.dtype,
            scale=data_matrix.scale,
        )


@dataclass(frozen=True)
class PublishedDataMatrixRecords:
    """Published data matrix records hold, by matrix id, what another process needs to read a solve's data matrices."""

    records: dict[int, PublishedDataMatrixRecord]
