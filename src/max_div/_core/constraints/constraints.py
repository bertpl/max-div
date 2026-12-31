"""Helper functions for handling constraints in numpy-based representation.

In order to be able to implement efficient numba-accelerated algorithms that deal with Constraint objects,
we need to convert them to numpy-based representations that numba can work with, so we can avoid numba object-mode,
which is dramatically slower.

Example:
  Constraints:
     [
          Constraint(int_set={0,1,2,3,4},   min_count=2, max_count=3),
          Constraint(int_set={10,11,12,13}, min_count=0, max_count=7),
          Constraint(int_set={3,11},        min_count=2, max_count=2),
     ]

  Will be represented to 2 numpy arrays:

    con_values:
        np.array([
            [2, 3],      # min_count, max_count for constraint 0
            [0, 7],      # min_count, max_count for constraint 1
            [2, 2],      # min_count, max_count for constraint 2
        ], dtype=np.int32)

    con_indices:
        -> Part 1 - first 2*m values indicate start/end indices in the array for each constraint
        -> Part 2 - followed by concatenated indices from each constraint's int_set

                 |-------- Part 1 ----------|----------- Part 2 ---------------|
          index:  0   1     2   3     4  5    6      10    11       14    15 16

        np.array([6, 11,   11, 15,   15,17,   0,1,2,3,4,   10,11,12,13,    3,11], dtype=np.int32)

                    |        |         |      ^^^^^^^^^    ^^^^^^^^^^^     ^^^^
                    |        |         |          |            |            |
                    |        |         +----->    |            |        con 2 indices
                    |        +------------->      |        con 1 indices
                    +-------------------->    con 0 indices

Notes:
    - use to_numpy_constraints(constraints, n) to convert a list of Constraint objects to (con_values, con_indices)
    - con_indices holds the items of each constraint and never changes: compiled functions declare it as read-only
    - con_values, however, is often modified during sampling to reflect how many more samples are needed, hence to keep
                  track of constraint satisfaction as sampling / solving a problem is progressing.
    - to_numpy_membership() derives the inverse mapping (item -> constraints containing it) from con_indices;
                  see its docstring for the packed layout.
    - PackedConstraints bundles the arrays that stay the same during a solve

"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from max_div._core._utils import is_non_bool_int
from max_div._core.jit import READONLY_INT32_ARRAY_TYPE, lazy_njit


# ==================================================================================================
#  Constraint class
# ==================================================================================================
@dataclass(frozen=True)
class Constraint:
    """Constraint indicating we want to sample at least `min_count` and at most `max_count` integers from `int_set`.

    `int_set` accepts any iterable of integers, such as a set or a numpy array, and is stored as a `frozenset`, so
    a repeated index counts once.  A `max_count` of `len(int_set)` or more leaves the count unbounded.

    `weight` scales how strongly this constraint's violations count toward the feasibility score (default 1); a
    larger weight makes the solver prioritize satisfying it over lower-weight constraints.

    A constraint is immutable, so it cannot change after a problem has checked that every `int_set` member is
    below its `n`; the constraint itself does not check this.
    """

    int_set: Collection[int]
    min_count: int
    max_count: int
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Store `int_set` as a frozenset and validate every field that needs no problem context.

        The check that every `int_set` member is below the problem's item count `n` happens at problem
        construction.  Some clarifications on non-trivial checks:

        - an empty `int_set` can constrain nothing, and its packed representation has no valid empty form;
        - negative or non-integral members cannot index the per-item numpy arrays, and a bool is rejected
          although Python counts it as an integer;
        - a negative `min_count` is satisfied by every selection, so the lower bound would silently do nothing;
        - a `min_count` above the size of `int_set` cannot be satisfied by any selection.
        """
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"Constraint weight must be finite and > 0 (got {self.weight}).")

        # --- int_set ----------------------------
        members = list(self.int_set)
        if not members:
            raise ValueError("Constraint int_set must not be empty.")
        if not all(is_non_bool_int(value) for value in members):
            raise ValueError("Constraint int_set members must be integers.")
        int_set = frozenset(int(value) for value in members)
        if min(int_set) < 0:
            raise ValueError(f"Constraint int_set members must be >= 0 (got {min(int_set)}).")
        object.__setattr__(self, "int_set", int_set)  # the dataclass is frozen

        # --- counts -----------------------------
        if not is_non_bool_int(self.min_count):
            raise ValueError(f"Constraint min_count must be an integer (got {self.min_count!r}).")
        if not is_non_bool_int(self.max_count):
            raise ValueError(
                f"Constraint max_count must be an integer (got {self.max_count!r}); "
                "a max_count of len(int_set) or more leaves the count unbounded."
            )
        if self.min_count < 0:
            raise ValueError(f"Constraint min_count must be >= 0 (got {self.min_count}).")
        if self.max_count < self.min_count:
            raise ValueError(f"Constraint max_count ({self.max_count}) must be >= min_count ({self.min_count}).")
        if self.min_count > len(int_set):
            raise ValueError(
                f"Constraint min_count ({self.min_count}) must not exceed the number of distinct int_set "
                f"members ({len(int_set)})."
            )


# ==================================================================================================
#  CONSTRUCTORS for numpy-based constraint representation
# ==================================================================================================
def to_numpy_constraints(
    constraints: Sequence[Constraint],
    n: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Convert a sequence of Constraint objects to their numba-compatible representation.

      - con_values: 2D numpy array of shape (m, 2) with min_count and max_count for each constraint
      - con_indices: 1D numpy array of shape (2*m + n_indices,): a 2m-element header of per-constraint
        [start, end) offsets, followed by the concatenated indices of all constraints.

    Each `max_count` is clipped to `n` in con_values, which keeps a large value, such as one meant as unbounded,
    within int32.  Clipping does not change which selections satisfy a constraint: no `int_set` has more than `n`
    members, so a `max_count` of `n` or more already leaves the count unbounded.

    Args:
        constraints: the constraints to convert.
        n: the number of items in the problem; every `int_set` member must be below it.

    Returns:
        tuple of (con_values, con_indices)

    Raises:
        ValueError: If a constraint references an item index of `n` or more.
    """
    # check indices against n
    for i, con in enumerate(constraints):
        largest = max(con.int_set)
        if largest >= n:
            raise ValueError(f"Constraint {i} references item index {largest}, outside the problem's [0, {n}) items.")

    # get dimensions
    m = len(constraints)
    n_indices = sum([len(con.int_set) for con in constraints])

    # pre-allocate
    con_values = np.empty((m, 2), dtype=np.int32)
    con_indices = np.empty((2 * m) + n_indices, dtype=np.int32)

    # build con_values
    for i, con in enumerate(constraints):
        con_values[i, 0] = np.int32(con.min_count)
        con_values[i, 1] = np.int32(min(con.max_count, n))

    # build con_indices
    i_start = 2 * m  # where we start filling in values from int_set for each constraint
    for i, con in enumerate(constraints):
        i_end = i_start + len(con.int_set)
        con_indices[2 * i] = np.int32(i_start)
        con_indices[(2 * i) + 1] = np.int32(i_end)
        # vectorize indices assignment for speed
        segment = np.fromiter(con.int_set, dtype=np.int32, count=len(con.int_set))
        segment.sort()
        con_indices[i_start:i_end] = segment
        i_start = i_end

    return con_values, con_indices


def required_item_mask(constraints: Sequence[Constraint], n: int) -> NDArray[np.bool] | None:
    """Return a length-n mask of the items in every feasible selection, or None when no item is required.

    An item is required when it belongs to a constraint whose `min_count` equals the size of its `int_set`:
    such a constraint is satisfied only when all of its members are selected.  An item that only a
    combination of constraints forces into the selection is not detected.
    """
    is_required = np.zeros(n, dtype=np.bool)
    for con in constraints:
        if con.min_count == len(con.int_set):
            is_required[list(con.int_set)] = True
    if is_required.any():
        return is_required
    else:
        return None


def to_numpy_membership(con_indices: NDArray[np.int32], m: int, n: int) -> NDArray[np.int32]:
    """Build the packed item→constraints array, the mirror image of con_indices.

    Layout mirrors con_indices: a header of 2*n (start, end) positions — one pair per item —
    followed by the concatenated per-item segments of constraint ids, each segment sorted
    small-to-large. Items in no constraint get an empty segment. Read a segment with
    `_np_con_membership`.

    The construction is vectorized over the already-packed con_indices, so it allocates no
    per-item Python objects.

    Args:
        con_indices: packed constraint→items array, as produced by to_numpy_constraints().
        m: number of constraints.
        n: total number of items.

    Returns:
        1D int32 array of shape (2*n + total number of (constraint, item) pairs,).
    """
    # flatten (constraint, item) pairs from con_indices
    starts = con_indices[0 : 2 * m : 2]
    ends = con_indices[1 : 2 * m : 2]
    lengths = (ends - starts).astype(np.int64)
    items = np.concatenate([con_indices[s:e] for s, e in zip(starts, ends)]) if m else np.empty(0, np.int32)
    con_ids = np.repeat(np.arange(m, dtype=np.int32), lengths)

    # stable sort by item: per-item segments come out contiguous, ids within a segment in constraint order
    order = np.argsort(items, kind="stable")
    payload = con_ids[order]
    counts = np.bincount(items, minlength=n)
    seg_ends = np.cumsum(counts)
    seg_starts = seg_ends - counts

    con_membership = np.empty(2 * n + len(payload), dtype=np.int32)
    con_membership[0 : 2 * n : 2] = 2 * n + seg_starts
    con_membership[1 : 2 * n : 2] = 2 * n + seg_ends
    con_membership[2 * n :] = payload
    return con_membership


# ==================================================================================================
#  LOW-LEVEL HANDLING of numpy-based constraint representation
# ==================================================================================================
@lazy_njit("int32(int32[:,:],int32)", inline="always", is_inline_only=True, fastmath=True, cache=True)
def _np_con_min_value(con_values: NDArray[np.int32], i_con: np.int32) -> np.int32:
    """Return min_value of i-th constraint from con_values array."""
    return con_values[i_con, 0]


@lazy_njit("int32(int32[:,:],int32)", inline="always", is_inline_only=True, fastmath=True, cache=True)
def _np_con_max_value(con_values: NDArray[np.int32], i_con: np.int32) -> np.int32:
    """Return max_value of i-th constraint from con_values array."""
    return con_values[i_con, 1]


@lazy_njit(
    f"{READONLY_INT32_ARRAY_TYPE}({READONLY_INT32_ARRAY_TYPE},int32)",
    inline="always",
    is_inline_only=True,
    fastmath=True,
    cache=True,
)
def _np_con_indices(con_indices: NDArray[np.int32], i_con: np.int32) -> NDArray[np.int32]:
    """Return the indices array for the i-th constraint from con_indices array."""
    start = con_indices[2 * i_con]
    end = con_indices[2 * i_con + 1]
    return con_indices[start:end]


# Deliberately NOT numba-compiled, unlike its mirror _np_con_indices: its only callers are
# SolverState's Python-level mutation methods, and an njit function called from Python pays
# boxing/dispatch overhead exceeding the two header reads it wraps.
def _np_con_membership(con_membership: NDArray[np.int32], index: int | np.int32) -> NDArray[np.int32]:
    """Return the constraint ids containing item `index` from the packed membership array (a view, no copy)."""
    i = 2 * int(index)  # a python int indexes faster than a numpy scalar
    return con_membership[con_membership[i] : con_membership[i + 1]]


@lazy_njit(
    f"{READONLY_INT32_ARRAY_TYPE}({READONLY_INT32_ARRAY_TYPE},int32)",
    inline="always",
    is_inline_only=True,
    fastmath=True,
    cache=True,
)
def _np_con_membership_compiled(con_membership: NDArray[np.int32], index: np.int32) -> NDArray[np.int32]:
    """Return the constraint ids containing item `index` from the packed membership array (a view, no copy).

    This is the counterpart of `_np_con_membership` for compiled functions, which can call only compiled functions.
    """
    return _np_con_indices(con_membership, index)  # the 2 arrays have the same layout, see to_numpy_membership


@lazy_njit(
    f"void(int32[:,:],{READONLY_INT32_ARRAY_TYPE},int32)",
    inline="always",
    is_inline_only=True,
    fastmath=True,
    cache=True,
)
def _np_con_subtract_drawn_item(
    con_values: NDArray[np.int32], con_membership: NDArray[np.int32], index: np.int32
) -> None:
    """Lower the min_value and max_value of each constraint that contains the drawn item `index`, in place."""
    for i_con in _np_con_membership_compiled(con_membership, index):
        con_values[i_con, 0] -= 1
        con_values[i_con, 1] -= 1


@lazy_njit("int32(int32[:,:])", inline="always", is_inline_only=False, fastmath=True, cache=True)
def _np_con_total_violation(con_values: NDArray[np.int32]) -> np.int32:
    """Return in total by how much constraints are not satisfied (unweighted, linear).

    Fast path for the common case (all weights 1, linear penalization); the weighted / quadratic
    generalization lives in `_np_con_total_weighted_violation`.

    This assumes con_values represents how many _additional_ samples to select from each constraint.
    """
    s = np.int32(0)
    for i_con in range(con_values.shape[0]):
        # at most one of the two ifs fires: min_count <= max_count is guaranteed at construction
        if con_values[i_con, 0] > 0:
            # not yet enough samples for this constraint
            s = s + con_values[i_con, 0]
        if con_values[i_con, 1] < 0:
            # too many samples for this constraint
            s = s - con_values[i_con, 1]
    return s


@lazy_njit(
    numba.float32(numba.int32[:, :], numba.float32[:], numba.boolean),
    inline="always",
    is_inline_only=False,
    fastmath=True,
    cache=True,
)
def _np_con_total_weighted_violation(
    con_values: NDArray[np.int32], con_weights: NDArray[np.float32], quadratic: bool
) -> np.float32:
    """Return the weighted total constraint violation `Σ wᵢ·pen(vᵢ)`.

    `vᵢ` is the per-constraint shortfall-plus-excess (as in `_np_con_total_violation`); `pen` is the
    square when `quadratic` else the identity.  The mode is branched once, outside the loop, so the
    per-constraint work never re-checks it.  The unweighted-linear case is served by the faster
    integer `_np_con_total_violation`; this function runs only when a weight differs from 1 or
    quadratic penalization is requested.

    This assumes con_values represents how many _additional_ samples to select from each constraint.
    """
    s = np.float32(0.0)
    if quadratic:
        for i_con in range(con_values.shape[0]):
            v = np.float32(0.0)
            if con_values[i_con, 0] > 0:
                v += np.float32(con_values[i_con, 0])
            if con_values[i_con, 1] < 0:
                v -= np.float32(con_values[i_con, 1])
            s += con_weights[i_con] * v * v
    else:
        for i_con in range(con_values.shape[0]):
            v = np.float32(0.0)
            if con_values[i_con, 0] > 0:
                v += np.float32(con_values[i_con, 0])
            if con_values[i_con, 1] < 0:
                v -= np.float32(con_values[i_con, 1])
            s += con_weights[i_con] * v
    return s


def _np_con_count_satisfied(con_values: NDArray[np.int32]) -> int:
    """Return the number of individually satisfied constraints.

    This assumes con_values represents how many _additional_ samples to select from each constraint.
    A constraint is satisfied when min_remaining <= 0 and max_remaining >= 0.
    """
    n_satisfied = 0
    for i_con in range(con_values.shape[0]):
        if con_values[i_con, 0] <= 0 and con_values[i_con, 1] >= 0:
            n_satisfied += 1
    return n_satisfied
