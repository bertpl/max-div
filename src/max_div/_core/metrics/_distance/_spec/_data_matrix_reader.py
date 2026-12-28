"""A data matrix reader returns the data matrices of one solve by their matrix id."""

from abc import ABC, abstractmethod

from max_div._core.metrics._distance._data_matrix import DataMatrix


# ==================================================================================================
#  DataMatrixReader
# ==================================================================================================
class DataMatrixReader(ABC):
    """A data matrix reader returns each data matrix of one solve by its matrix id.

    Each data matrix of a solve has an integer matrix id, which a `DistanceSpec` names.
    """

    @abstractmethod
    def data_matrix(self, matrix_id: int) -> DataMatrix:
        """Return the data matrix with the given id.

        The distance store keeps the array of the data matrix without copying it, so the array must stay valid while
        the store is in use, and must already have the layout that `DistanceStore.full_matrix` or
        `DistanceStore.lazy` requires.
        """
