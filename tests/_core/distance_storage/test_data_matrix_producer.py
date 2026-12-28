import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core.distance_storage.allocation import InProcessDataMatrixAllocator, SharedMemoryDataMatrixAllocator
from max_div._core.distance_storage.data_matrix_producer import (
    AdoptingDataMatrixProducer,
    Computing16BitDataMatrixProducer,
    ComputingDataMatrixProducer,
    DataMatrixProducer,
    ExpandingDataMatrixProducer,
)
from max_div._core.metrics._distance import DataMatrix


def _vectors() -> np.ndarray:
    """Return a small float32 array for a producer to hand over."""
    return np.ascontiguousarray(np.random.default_rng(5).random((4, 3), dtype=np.float32))


def _counting_producer(calls: list[int]) -> ComputingDataMatrixProducer:
    """Return a producer of a 2x2 matrix of ones that records each time it computes."""

    def _fill_with_ones(buffer: np.ndarray) -> None:
        calls.append(1)
        buffer[:] = 1.0

    return ComputingDataMatrixProducer((2, 2), _fill_with_ones)


# ==================================================================================================
#  AdoptingDataMatrixProducer
# ==================================================================================================
def test_adopting_producer_hands_over_the_array_itself_in_process():
    """In this process, the data matrix holds the adopted array itself."""
    # --- arrange ----------------------
    vectors = _vectors()

    # --- act / assert -----------------
    assert AdoptingDataMatrixProducer(vectors).produce(0, InProcessDataMatrixAllocator()).array is vectors


def test_adopting_producer_is_copied_into_shared_memory_under_its_id():
    """In shared memory, an adopted array is copied into a segment, and its name is recorded under the matrix id."""
    # --- arrange ----------------------
    vectors = _vectors()
    allocator = SharedMemoryDataMatrixAllocator()

    # --- act --------------------------
    copied = np.array(AdoptingDataMatrixProducer(vectors).produce(3, allocator).array)
    matrix_ids = list(allocator.segment_names)
    allocator.close()

    # --- assert -----------------------
    np.testing.assert_array_equal(copied, vectors)
    assert matrix_ids == [3]


# ==================================================================================================
#  ComputingDataMatrixProducer
# ==================================================================================================
def test_computing_producer_computes_into_the_buffer_that_the_allocator_allocates():
    """A computing producer fills a buffer of its shape and returns that buffer, so the matrix is never copied."""
    # --- arrange ----------------------
    filled_buffers = []

    def _fill_with_sevens(buffer: np.ndarray) -> None:
        buffer[:] = 7.0
        filled_buffers.append(buffer)

    # --- act --------------------------
    data_matrix = ComputingDataMatrixProducer((2, 3), _fill_with_sevens).produce(1, InProcessDataMatrixAllocator())

    # --- assert -----------------------
    assert len(filled_buffers) == 1
    assert filled_buffers[0] is data_matrix.array
    np.testing.assert_array_equal(data_matrix.array, np.full((2, 3), 7.0, dtype=np.float32))


def test_computing_producer_requires_its_shape():
    """The shape is a required field, although it implements the abstract `shape` property of the base class."""
    # --- act / assert -----------------
    with pytest.raises(TypeError, match="shape"):
        ComputingDataMatrixProducer(compute_into=print)  # ty: ignore[missing-argument]


# ==================================================================================================
#  ExpandingDataMatrixProducer
# ==================================================================================================
def test_expanding_producer_writes_each_distance_to_both_halves():
    """Condensed distances become a full float32 matrix with a zero diagonal."""
    # --- arrange ----------------------
    condensed = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    # --- act --------------------------
    data_matrix = ExpandingDataMatrixProducer(condensed, n=3).produce(1, InProcessDataMatrixAllocator())

    # --- assert -----------------------
    np.testing.assert_array_equal(data_matrix.array, squareform(condensed))
    assert data_matrix.array.dtype == np.float32


# ==================================================================================================
#  Computing16BitDataMatrixProducer
# ==================================================================================================
def test_computing_16bit_producer_returns_the_data_matrix_that_its_function_returns():
    """The function fills a uint16 buffer of the producer's shape, and decides the scale."""

    # --- arrange ----------------------
    def _fill_with_sevens(buffer: np.ndarray) -> DataMatrix:
        buffer[:] = 7
        return DataMatrix(buffer, scale=np.float32(0.5))

    # --- act --------------------------
    data_matrix = Computing16BitDataMatrixProducer((2, 2), _fill_with_sevens).produce(1, InProcessDataMatrixAllocator())

    # --- assert -----------------------
    np.testing.assert_array_equal(data_matrix.array, np.full((2, 2), 7, dtype=np.uint16))
    assert data_matrix.array.dtype == np.uint16
    assert data_matrix.scale == 0.5


# ==================================================================================================
#  Shape and size
# ==================================================================================================
@pytest.mark.parametrize(
    "producer, is_adopted_array_copied, expected_bytes",
    [
        (AdoptingDataMatrixProducer(np.zeros((4, 3), dtype=np.float32)), False, 0),
        (AdoptingDataMatrixProducer(np.zeros((4, 3), dtype=np.float32)), True, 48),
        (ComputingDataMatrixProducer((5, 5), print), False, 100),
        (ComputingDataMatrixProducer((5, 5), print), True, 100),
        (ExpandingDataMatrixProducer(np.zeros(10, dtype=np.float32), n=5), False, 100),
        (Computing16BitDataMatrixProducer((5, 5), print), False, 50),
    ],
    ids=["adopted-in-place", "adopted-copied", "computed", "computed-adopted-copied", "expanded", "computed-16-bit"],
)
def test_bytes_to_allocate_counts_a_computed_matrix_and_an_adopted_one_only_when_copied(
    producer: DataMatrixProducer, is_adopted_array_copied: bool, expected_bytes: int
):
    """Producing allocates the output buffer of a computed matrix, and the copy of an adopted array, if made."""
    # --- act / assert -----------------
    assert producer.bytes_to_allocate(is_adopted_array_copied) == expected_bytes


def test_every_producer_states_the_shape_of_its_matrix():
    """An adopting producer states its array's shape; a computing producer states its buffer's."""
    # --- act / assert -----------------
    assert AdoptingDataMatrixProducer(_vectors()).shape == (4, 3)
    assert ComputingDataMatrixProducer((2, 3), print).shape == (2, 3)


# ==================================================================================================
#  DataMatrixProducer.produce_all
# ==================================================================================================
def test_produce_all_produces_each_data_matrix_once_under_its_id():
    """Every producer runs once, and its data matrix is returned under its matrix id."""
    # --- arrange ----------------------
    vectors = _vectors()
    calls: list[int] = []

    # --- act --------------------------
    data_matrices = DataMatrixProducer.produce_all(
        {0: AdoptingDataMatrixProducer(vectors), 2: _counting_producer(calls)}, InProcessDataMatrixAllocator()
    )

    # --- assert -----------------------
    assert sorted(data_matrices) == [0, 2]
    assert data_matrices[0].array is vectors
    np.testing.assert_array_equal(data_matrices[2].array, np.ones((2, 2), dtype=np.float32))
    assert calls == [1]
