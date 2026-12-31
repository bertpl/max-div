"""`PackedConstraints` holds everything about a problem's constraints that stays the same during a solve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .constraints import Constraint, required_item_mask, to_numpy_constraints, to_numpy_membership

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PackedConstraints:
    """The constraints of a problem as read-only numpy arrays.

    The constructor makes the given arrays themselves read-only, without copying them, so writing to one of them
    raises an error. A compiled function accepts a read-only array only if its signature declares that parameter as
    read-only, for example with `READONLY_INT32_ARRAY_TYPE`.

    Attributes:
        con_bounds: The minimum and maximum count of each constraint over a whole selection (m x 2), with each
            maximum clipped to the number of items, as `to_numpy_constraints` returns them.
        con_indices: The items of each constraint, in the format of `to_numpy_constraints`.
        con_membership: The constraints of each item, in the format of `to_numpy_membership`; None when the problem
            has no constraints, to save the memory of an array that grows with the number of items.
        con_weights: The violation weight of each constraint.
        is_required: A mask of the items that `required_item_mask` finds to be part of every feasible selection;
            None when it finds no such item.
    """

    con_bounds: NDArray[np.int32]
    con_indices: NDArray[np.int32]
    con_membership: NDArray[np.int32] | None
    con_weights: NDArray[np.float64]
    is_required: NDArray[np.bool] | None

    def __post_init__(self) -> None:
        """Make the arrays read-only, in place."""
        for array in (self.con_bounds, self.con_indices, self.con_membership, self.con_weights, self.is_required):
            if array is not None:
                array.setflags(write=False)

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def new(cls, constraints: Sequence[Constraint], n: int) -> PackedConstraints:
        """Pack the constraints of a problem with `n` items.

        Raises:
            ValueError: If a constraint references an item index of `n` or more.
        """
        con_bounds, con_indices = to_numpy_constraints(constraints, n)
        if constraints:
            con_membership = to_numpy_membership(con_indices, m=len(constraints), n=n)
        else:
            con_membership = None
        return cls(
            con_bounds=con_bounds,
            con_indices=con_indices,
            con_membership=con_membership,
            con_weights=np.array([con.weight for con in constraints], dtype=np.float64),
            is_required=required_item_mask(constraints, n),
        )
