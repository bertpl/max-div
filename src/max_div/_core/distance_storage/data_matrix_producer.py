"""A data matrix producer says how a solve's data matrix is produced: as an existing array, or computed into a buffer.

The producer decides the contents of the data matrix, and the data matrix allocator that it is
given decides where the matrix lives; see `allocation`.

A producer produces its matrix only when a data matrix reader or publisher runs it, so the distance
storage plan can describe every data matrix, and check that the matrices fit in memory, before any
of them is computed.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.typing import NDArray

from max_div._core.metrics._distance import (
    DataMatrix,
    convert_condensed_float32_to_full_uint16,
    convert_full_float32_to_full_uint16,
    expand_condensed,
)

from .allocation import DataMatrixAllocator
from .memory_budget import data_matrix_bytes


# ==================================================================================================
#  DataMatrixProducer
# ==================================================================================================
class DataMatrixProducer(ABC):
    """A data matrix producer produces one data matrix through an allocator, which decides where the matrix lives."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the data matrix; its first axis is the item count."""

    @abstractmethod
    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Return the data matrix, placed by the allocator under the given matrix id."""

    @abstractmethod
    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size in bytes of the allocations made while producing the data matrix.

        Args:
            is_adopted_array_copied: whether the allocator copies an array that it adopts, as the
                shared-memory allocator does.
        """

    def build_16bit_producer(self) -> "Computing16BitDataMatrixProducer":
        """Return the producer of a 16-bit copy of the user's distances.

        Raises:
            TypeError: If this producer holds no distances that the user supplied.
        """
        raise TypeError(
            f"16-bit storage can only convert distances that the user supplied; got a matrix from {self!r}."
        )

    @staticmethod
    def produce_all(
        producers: Mapping[int, "DataMatrixProducer"], allocator: DataMatrixAllocator
    ) -> dict[int, DataMatrix]:
        """Return every data matrix by matrix id, each produced once by its producer through the allocator."""
        return {matrix_id: producer.produce(matrix_id, allocator) for matrix_id, producer in producers.items()}


# ==================================================================================================
#  Kinds of producer
# ==================================================================================================
@dataclass(frozen=True, eq=False)
class AdoptingDataMatrixProducer(DataMatrixProducer):
    """An adopting data matrix producer hands an existing array, such as the user's vectors, to the allocator."""

    array: NDArray[np.float32]

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the array."""
        return self.array.shape

    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Place this producer's array through the allocator, and return the placed array as a data matrix."""
        return DataMatrix(allocator.adopt(matrix_id, self.array), scale=np.float32(1.0))

    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size of the array when the allocator copies it, and 0 when it does not."""
        if is_adopted_array_copied:
            return self.array.nbytes
        else:
            return 0

    def build_16bit_producer(self) -> "Computing16BitDataMatrixProducer":
        """Return the producer of a 16-bit copy of the array, which must be a full distance matrix, not vectors."""
        return Computing16BitDataMatrixProducer(self.shape, partial(convert_full_float32_to_full_uint16, self.array))


@dataclass(frozen=True, eq=False)
class ExpandingDataMatrixProducer(DataMatrixProducer):
    """An expanding data matrix producer expands condensed distances into a full matrix in the allocator's buffer.

    It keeps the condensed distances in a field, so that they can also be converted to a matrix with 16 bits per
    distance without first being expanded into a 32-bit matrix.
    """

    condensed: NDArray[np.float32]
    n: int = field(kw_only=True)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the full matrix."""
        return self.n, self.n

    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Allocate a buffer for the full matrix, expand the distances into it, and return the data matrix."""
        buffer = allocator.allocate(matrix_id, self.shape, np.float32)
        return DataMatrix(expand_condensed(self.condensed, self.n, out=buffer), scale=np.float32(1.0))

    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size of the full matrix, which every allocator allocates."""
        return data_matrix_bytes(self.shape, np.float32)

    def build_16bit_producer(self) -> "Computing16BitDataMatrixProducer":
        """Return the producer that converts the condensed distances to a full matrix with 16 bits per distance."""
        return Computing16BitDataMatrixProducer(
            self.shape,
            lambda buffer: convert_condensed_float32_to_full_uint16(self.condensed, n=self.n, out=buffer),
        )


@dataclass(frozen=True, eq=False, slots=True)
class ComputingDataMatrixProducer(DataMatrixProducer):
    """A computing data matrix producer computes its matrix into a buffer from the allocator, so it is never copied."""

    # `slots=True` turns this field into a slot attribute on the generated class, and that attribute
    # overrides the abstract `shape` property inherited from `DataMatrixProducer`.  The explicit
    # `field()` keeps the field required: without it, the dataclass would take the inherited
    # property object as the field's default.
    shape: tuple[int, ...] = field()
    # compute_into writes the whole matrix into its buffer argument
    compute_into: Callable[[NDArray[np.float32]], object]

    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Allocate a buffer of this producer's shape, compute the matrix into it, and return the data matrix."""
        buffer = allocator.allocate(matrix_id, self.shape, np.float32)
        self.compute_into(buffer)
        return DataMatrix(buffer, scale=np.float32(1.0))

    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size of the buffer, which every allocator allocates."""
        return data_matrix_bytes(self.shape, np.float32)


@dataclass(frozen=True, eq=False, slots=True)
class Computing16BitDataMatrixProducer(DataMatrixProducer):
    """A computing 16-bit data matrix producer computes a distance matrix with 16 bits per distance into a buffer.

    Each distance is divided by the scale of the matrix before it is stored.  The scale follows from the largest
    distance, so the function that computes the matrix also determines the scale, and returns both as a data matrix.
    """

    shape: tuple[int, ...] = field()  # `field()` keeps the field required, as in `ComputingDataMatrixProducer`
    # compute_into writes the whole matrix into its buffer argument, and returns the data matrix over that buffer
    compute_into: Callable[[NDArray[np.uint16]], DataMatrix]

    def produce(self, matrix_id: int, allocator: DataMatrixAllocator) -> DataMatrix:
        """Allocate a uint16 buffer of this producer's shape, compute the matrix into it, and return the data matrix."""
        return self.compute_into(allocator.allocate(matrix_id, self.shape, np.uint16))

    def bytes_to_allocate(self, is_adopted_array_copied: bool) -> int:
        """Return the size of the buffer, which every allocator allocates."""
        return data_matrix_bytes(self.shape, np.uint16)
