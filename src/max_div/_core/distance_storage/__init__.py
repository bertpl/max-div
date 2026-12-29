"""This package stores a solve's pairwise distances, following the storage type that the user chose.

"Storage type" names a `DistanceStorageType` value throughout this package; "kind" is reserved for
`DistanceStore.kind`, the integer by which the compiled functions tell a full-matrix store from a lazy one.

- `storage` holds the public choice.
- `memory_budget` sizes a data matrix in bytes and probes the machine's RAM.
- `data_matrix_producer` says how each data matrix of a solve is produced; a data matrix is the array that a
  distance store reads, together with its scale: the factor that converts the array's values to the actual distances
  or coordinates.
- `storage_plan` decides, before a solve starts, how each distance of a solve is stored and which data
  matrices its distance stores read.  It refuses a solve whose data matrices cannot fit in memory, and warns
  about full matrices that take most of it.
- `allocation` decides where the array of each data matrix is placed in memory.
- `data_matrix_readers` returns a solve's data matrices by matrix id, in a single solve or in a worker of a
  parallel solve.
- `data_matrix_publisher` produces the data matrices of a parallel solve in shared memory, and records for its
  workers where to find each data matrix.
"""

from .data_matrix_producer import (
    AdoptingDataMatrixProducer,
    Computing16BitDataMatrixProducer,
    ComputingDataMatrixProducer,
    DataMatrixProducer,
    ExpandingDataMatrixProducer,
)
from .data_matrix_publisher import PublishedDataMatrixRecords, SharedMemoryDataMatrixPublisher
from .data_matrix_readers import InProcessDataMatrixReader, SharedMemoryDataMatrixReader
from .memory_budget import total_physical_memory_bytes
from .storage import DistanceStorageChoice, DistanceStorageType, DistanceStorageTypes
from .storage_plan import USER_MATRIX_ID, DistanceStoragePlan

__all__ = [
    "USER_MATRIX_ID",
    "AdoptingDataMatrixProducer",
    "Computing16BitDataMatrixProducer",
    "ComputingDataMatrixProducer",
    "DataMatrixProducer",
    "DistanceStorageChoice",
    "DistanceStoragePlan",
    "DistanceStorageType",
    "DistanceStorageTypes",
    "ExpandingDataMatrixProducer",
    "InProcessDataMatrixReader",
    "PublishedDataMatrixRecords",
    "SharedMemoryDataMatrixPublisher",
    "SharedMemoryDataMatrixReader",
    "total_physical_memory_bytes",
]
