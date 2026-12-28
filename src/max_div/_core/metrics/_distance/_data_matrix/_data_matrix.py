"""A data matrix is the array that a distance store reads, together with the scale of its values."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


# ==================================================================================================
#  DataMatrix
# ==================================================================================================
@dataclass(frozen=True, eq=False)
class DataMatrix:
    """A data matrix holds a full distance matrix or a set of vectors, and the scale of the stored values.

    Each actual value, which is a distance or a coordinate, equals the scale times the number that an array
    element represents.  The element type of the array says how an element represents that number:

    - **float32:** the element is the actual value itself, so the scale is always 1.
    - **uint16:** the element holds the bits of a floating-point number with 5 exponent bits, 11 fraction bits
      and no sign bit; the exponent bias is 15, as in float16.  The scale can be any positive, finite number.

    Raises:
        ValueError: If the array has another element type, or a scale that its element type does not allow.
    """

    array: NDArray
    scale: np.float32 = field(kw_only=True)

    def __post_init__(self) -> None:
        """Reject an unsupported element type, and a scale that the element type does not allow."""
        dtype = self.array.dtype
        if dtype == np.float32:
            is_valid = self.scale == 1
        elif dtype == np.uint16:
            is_valid = 0 < self.scale < np.inf
        else:
            is_valid = False
        if not is_valid:
            raise ValueError(
                "A data matrix holds float32 values with a scale of 1, or uint16 values with a positive, finite scale; "
                f"got {dtype} values with a scale of {self.scale}."
            )
