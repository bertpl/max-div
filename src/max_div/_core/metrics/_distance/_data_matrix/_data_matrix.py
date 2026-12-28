"""A data matrix is the array that a distance store reads, together with the scale of its values."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


# ==================================================================================================
#  DataMatrix
# ==================================================================================================
@dataclass(frozen=True, eq=False)
class DataMatrix:
    """A data matrix holds a full distance matrix or a set of vectors, and the scale of the stored values.

    The actual value, a distance or a coordinate, is the stored value times the scale.  The element type
    of the array says how the values are stored:

    - **float32:** the actual values themselves, so the scale is always 1 and is never read;
    - **uint16:** the 16 bits of a floating-point number, with any positive scale.

    Raises:
        ValueError: If the array has another element type, or a scale that its element type does not allow.
    """

    array: NDArray
    scale: np.float32

    def __post_init__(self) -> None:
        """Reject an element type or a scale that no distance store can read."""
        dtype = self.array.dtype
        if dtype == np.float32:
            is_valid = self.scale == 1
        elif dtype == np.uint16:
            is_valid = 0 < self.scale < np.inf
        else:
            is_valid = False
        if not is_valid:
            raise ValueError(
                "A data matrix holds float32 values with a scale of 1, or uint16 values with a positive scale; "
                f"got {dtype} values with a scale of {self.scale}."
            )

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def unscaled(cls, array: NDArray[np.float32]) -> "DataMatrix":
        """Return the data matrix over a float32 array, which holds the actual values."""
        return cls(array, np.float32(1.0))
