import numpy as np
import pytest

from max_div._core._utils import attach_shared_memory_segment
from max_div._core.distance_storage.allocation import InProcessDataMatrixAllocator, SharedMemoryDataMatrixAllocator


def _vectors() -> np.ndarray:
    """Return a small float32 array to adopt."""
    return np.ascontiguousarray(np.random.default_rng(3).random((5, 2), dtype=np.float32))


# ==================================================================================================
#  InProcessDataMatrixAllocator
# ==================================================================================================
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_in_process_allocate_returns_a_fresh_writable_buffer(dtype: type[np.generic]):
    """In this process, a buffer is a plain numpy array of the requested element type that a producer can fill."""
    # --- act --------------------------
    buffer = InProcessDataMatrixAllocator().allocate(1, (5, 5), dtype)

    # --- assert -----------------------
    assert buffer.shape == (5, 5)
    assert buffer.dtype == dtype
    assert buffer.flags.writeable


def test_in_process_adopt_returns_the_array_itself():
    """In this process, adopting copies nothing: `adopt` returns the array that it was given."""
    # --- arrange ----------------------
    vectors = _vectors()

    # --- act / assert -----------------
    assert InProcessDataMatrixAllocator().adopt(0, vectors) is vectors


# ==================================================================================================
#  SharedMemoryDataMatrixAllocator
# ==================================================================================================
def test_shared_allocator_creates_one_segment_per_matrix_id():
    """Each data matrix is placed in a segment of its own, whose name the allocator returns by matrix id."""
    # --- arrange ----------------------
    allocator = SharedMemoryDataMatrixAllocator()

    # --- act --------------------------
    allocator.allocate(1, (3, 3), np.float32)
    allocator.adopt(0, _vectors())
    segment_names = allocator.segment_names
    allocator.close()

    # --- assert -----------------------
    assert sorted(segment_names) == [0, 1]
    assert segment_names[0] != segment_names[1]


def test_shared_adopt_copies_the_array_into_its_segment():
    """Adopting copies the array into the segment, so the returned array holds the same values in other memory."""
    # --- arrange ----------------------
    allocator = SharedMemoryDataMatrixAllocator()
    vectors = _vectors()

    # --- act --------------------------
    adopted = allocator.adopt(0, vectors)
    copied = np.array(adopted)
    shares_memory = np.shares_memory(adopted, vectors)
    allocator.close()

    # --- assert -----------------------
    assert not shares_memory
    np.testing.assert_array_equal(copied, vectors)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_shared_segment_reads_back_what_was_written(dtype: type[np.generic]):
    """Attaching to a segment by its name reads the bytes that were written into the allocated buffer."""
    # --- arrange ----------------------
    allocator = SharedMemoryDataMatrixAllocator()
    matrix = np.arange(9, dtype=dtype).reshape(3, 3)
    allocator.allocate(4, (3, 3), dtype)[:] = matrix

    # --- act --------------------------
    segment = attach_shared_memory_segment(allocator.segment_names[4])
    seen = np.array(np.ndarray((3, 3), dtype=dtype, buffer=segment.buf))
    segment.close()
    allocator.close()

    # --- assert -----------------------
    np.testing.assert_array_equal(seen, matrix)


def test_shared_degenerate_shape_still_gets_a_segment():
    """An empty array still gets a segment, because the operating system rejects a segment of zero bytes."""
    # --- arrange ----------------------
    allocator = SharedMemoryDataMatrixAllocator()

    # --- act --------------------------
    buffer = allocator.allocate(1, (0, 0), np.float32)
    segment_names = allocator.segment_names
    allocator.close()

    # --- assert -----------------------
    assert buffer.shape == (0, 0)
    assert list(segment_names) == [1]


def test_shared_close_forgets_its_segments():
    """A second close is harmless, and the segment names stay available."""
    # --- arrange ----------------------
    allocator = SharedMemoryDataMatrixAllocator()
    allocator.allocate(1, (2, 2), np.float32)

    # --- act --------------------------
    allocator.close()
    allocator.close()

    # --- assert -----------------------
    assert list(allocator.segment_names) == [1]
