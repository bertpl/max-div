from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest

from max_div._core.distance_storage.allocation import DataMatrixAllocator
from max_div._core.distance_storage.data_matrix_producer import (
    AdoptingDataMatrixProducer,
    ComputingDataMatrixProducer,
    DataMatrixProducer,
)
from max_div._core.distance_storage.data_matrix_publisher import SharedMemoryDataMatrixPublisher
from max_div._core.distance_storage.data_matrix_readers import SharedMemoryDataMatrixReader
from max_div._core.metrics._distance import DataMatrix


def _vectors() -> np.ndarray:
    """Return a small float32 array for a producer to hand over."""
    return np.ascontiguousarray(np.random.default_rng(11).random((4, 2), dtype=np.float32))


def _fill_with_ones(buffer: np.ndarray) -> None:
    """Write ones into the whole buffer."""
    buffer[:] = 1.0


def _fail(buffer: np.ndarray) -> None:
    """Raise, as a producer that cannot compute its data matrix does."""
    raise RuntimeError("cannot compute this data matrix")


def test_publisher_publishes_every_data_matrix_under_its_id():
    """Publishing produces every data matrix in shared memory, and a reader finds each one under its id."""
    # --- arrange ----------------------
    vectors = _vectors()
    producers = {0: AdoptingDataMatrixProducer(vectors), 5: ComputingDataMatrixProducer((2, 2), _fill_with_ones)}

    # --- act --------------------------
    with (
        SharedMemoryDataMatrixPublisher(producers) as published_matrix_records,
        SharedMemoryDataMatrixReader(published_matrix_records) as reader,
    ):
        read_vectors, read_ones = np.array(reader.data_matrix(0).array), np.array(reader.data_matrix(5).array)

    # --- assert -----------------------
    assert sorted(published_matrix_records.records) == [0, 5]
    np.testing.assert_array_equal(read_vectors, vectors)
    np.testing.assert_array_equal(read_ones, np.ones((2, 2), dtype=np.float32))


@dataclass(frozen=True)
class _Uint16DataMatrixProducer(DataMatrixProducer):
    """This test producer places a given uint16 data matrix, whose scale is not 1."""

    data_matrix: DataMatrix

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the given array."""
        return self.data_matrix.array.shape

    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Copy the given array into a buffer of the allocator."""
        buffer = allocator.allocate(matrix_id, self.shape, np.uint16)
        buffer[:] = self.data_matrix.array
        return DataMatrix(buffer, scale=self.data_matrix.scale)

    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size of the array; the publisher does not ask for it."""
        return self.data_matrix.array.nbytes


def test_a_published_uint16_data_matrix_keeps_its_element_type_and_its_scale():
    """A reader over shared memory returns the values, the element type and the scale of a uint16 data matrix."""
    # --- arrange ----------------------
    array = np.arange(9, dtype=np.uint16).reshape(3, 3)
    producers = {2: _Uint16DataMatrixProducer(DataMatrix(array, scale=np.float32(2.0**-16)))}

    # --- act --------------------------
    with (
        SharedMemoryDataMatrixPublisher(producers) as published_matrix_records,
        SharedMemoryDataMatrixReader(published_matrix_records) as reader,
    ):
        data_matrix = reader.data_matrix(2)
        read_array, read_scale = np.array(data_matrix.array), data_matrix.scale
        del data_matrix  # its array views the segment, and reading it after the block would crash the process

    # --- assert -----------------------
    assert read_array.dtype == np.uint16
    np.testing.assert_array_equal(read_array, array)
    assert read_scale == np.float32(2.0**-16)


def test_leaving_the_publisher_destroys_the_segments():
    """After the block every segment is destroyed, so its name no longer resolves."""
    # --- arrange ----------------------
    with SharedMemoryDataMatrixPublisher({0: AdoptingDataMatrixProducer(_vectors())}) as published_matrix_records:
        segment_name = published_matrix_records.records[0].segment_name

    # --- act / assert -----------------
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=segment_name).close()


def test_a_failing_producer_propagates_its_error():
    """When a producer raises, the publisher raises the same error and no block runs."""
    # --- arrange ----------------------
    producers = {0: AdoptingDataMatrixProducer(_vectors()), 1: ComputingDataMatrixProducer((2, 2), _fail)}

    # --- act / assert -----------------
    with pytest.raises(RuntimeError, match="cannot compute"), SharedMemoryDataMatrixPublisher(producers):
        pass
