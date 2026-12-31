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

    Writing to one of the arrays raises an error. A compiled function accepts them only if its signature declares
    the parameter as read-only, as `READONLY_INT32_ARRAY_TYPE` does.

    Attributes:
        con_bounds: The minimum and maximum count of each constraint, as the problem gives them (m x 2).
        con_indices: The items of each constraint, in the format of `to_numpy_constraints`.
        con_membership: The constraints of each item, in the format of `to_numpy_membership`; None when the problem
            has no constraints, so that an unconstrained solve holds no array with an entry per item.
        con_weights: The penalty weight of each constraint.
        is_required: A mask of the items in every feasible selection, as `required_item_mask` finds them; None when
            no item is required.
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
        return cls(
            con_bounds=con_bounds,
            con_indices=con_indices,
            con_membership=to_numpy_membership(con_indices, m=len(constraints), n=n) if constraints else None,
            con_weights=np.array([con.weight for con in constraints], dtype=np.float64),
            is_required=required_item_mask(constraints, n),
        )
