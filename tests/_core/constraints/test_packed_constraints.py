import dataclasses

import numpy as np
import pytest

from max_div._core.constraints import Constraint, PackedConstraints, _np_con_membership

_N = 6
_CONSTRAINTS = [
    Constraint(int_set={0, 1, 2}, min_count=1, max_count=2, weight=2.5),
    Constraint(int_set={2, 4}, min_count=2, max_count=2),  # items 2 and 4 are required
]


def test_packed_constraints_new():
    """`new` packs the bounds, items and weights per constraint, and the constraints and required flag per item."""
    # --- act --------------------------
    packed_constraints = PackedConstraints.new(_CONSTRAINTS, n=_N)

    # --- assert -----------------------
    con_membership = packed_constraints.con_membership
    assert packed_constraints.con_bounds.tolist() == [[1, 2], [2, 2]]
    assert packed_constraints.con_indices.tolist() == [4, 7, 7, 9, 0, 1, 2, 2, 4]
    assert [_np_con_membership(con_membership, i).tolist() for i in range(_N)] == [[0], [0], [0, 1], [], [1], []]
    assert packed_constraints.con_weights.dtype == np.float64
    assert packed_constraints.con_weights.tolist() == [2.5, 1.0]
    assert packed_constraints.is_required.tolist() == [False, False, True, False, True, False]


@pytest.mark.parametrize("field_name", [field.name for field in dataclasses.fields(PackedConstraints)])
def test_packed_constraints_arrays_are_read_only(field_name: str):
    """Writing to any of the arrays raises."""
    # --- arrange ----------------------
    array = getattr(PackedConstraints.new(_CONSTRAINTS, n=_N), field_name)

    # --- act & assert -----------------
    with pytest.raises(ValueError, match="read-only"):
        array[0] = 0


def test_packed_constraints_without_constraints():
    """Without constraints, `con_membership` and `is_required` are None and the other arrays are empty."""
    # --- act --------------------------
    packed_constraints = PackedConstraints.new([], n=_N)

    # --- assert -----------------------
    assert packed_constraints.con_membership is None
    assert packed_constraints.is_required is None
    assert packed_constraints.con_bounds.shape == (0, 2)
    assert packed_constraints.con_indices.shape == (0,)
    assert packed_constraints.con_weights.shape == (0,)


def test_packed_constraints_without_required_items():
    """`is_required` is None when no constraint needs all of its items, while `con_membership` is present."""
    # --- act --------------------------
    packed_constraints = PackedConstraints.new(_CONSTRAINTS[:1], n=_N)

    # --- assert -----------------------
    assert packed_constraints.is_required is None
    assert packed_constraints.con_membership is not None
