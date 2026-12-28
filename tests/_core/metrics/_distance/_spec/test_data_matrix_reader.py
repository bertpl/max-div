import numpy as np
import pytest

from max_div._core.metrics._distance import DataMatrix, DataMatrixReader


def test_a_reader_must_implement_data_matrix():
    """A reader without `data_matrix` cannot be created, and one that implements it returns its matrices by id."""

    # --- arrange ----------------------
    class _Incomplete(DataMatrixReader):
        """This reader leaves `data_matrix` unimplemented."""

    class _Complete(DataMatrixReader):
        """This reader returns a 2x2 data matrix filled with the requested id."""

        def data_matrix(self, matrix_id: int) -> DataMatrix:
            """Return a 2x2 data matrix filled with `matrix_id`."""
            return DataMatrix(np.full((2, 2), matrix_id, dtype=np.float32), scale=np.float32(1.0))

    # --- act / assert -----------------
    with pytest.raises(TypeError):
        _Incomplete()
    assert _Complete().data_matrix(3).array[0, 0] == 3.0
