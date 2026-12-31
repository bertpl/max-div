import numpy as np
from numpy.typing import NDArray

from max_div._core._random._randint import randint1, randint_constrained
from max_div._core._random._randint._randint_constrained import (
    _augment_probabilities,
    _compute_score_threshold,
    _find_largest_probability,
)
from max_div._core.constraints.constraints import (
    _np_con_indices,
    _np_con_max_value,
    _np_con_membership_compiled,
    _np_con_min_value,
    _np_con_subtract_drawn_item,
)
from max_div._core.jit import READONLY_INT32_ARRAY_TYPE, lazy_njit

# A constraint is unmet while it still needs items to reach its min_count. A draw visits only the members of unmet
# constraints while they are at most this fraction of `n`; otherwise it scores all `n` items by how much each one helps
# to meet the constraints.
#
# Visiting a member takes longer than scoring an item, so visiting only the members is faster only while they are few.
# 1/32 is the largest measured fraction at which it was faster for every measured number of items and constraints.
_MAX_VISITED_MEMBERS_FRACTION = 1 / 32


# ==================================================================================================
#  choice_constrained
# ==================================================================================================
@lazy_njit(
    f"int32[::1](int32, int32[::1], int32, float32[::1], uint64[::1], int32[:, ::1], {READONLY_INT32_ARRAY_TYPE}, "
    f"{READONLY_INT32_ARRAY_TYPE}, boolean, int32)",
    fastmath=True,
    cache=True,
)
def choice_constrained(
    n: np.int32,
    values: NDArray[np.int32],
    k: np.int32,
    p: NDArray[np.float32],
    rng_state: NDArray[np.uint64],
    con_values: NDArray[np.int32],
    con_indices: NDArray[np.int32],
    con_membership: NDArray[np.int32],
    eager: bool,
    k_context: np.int32,
) -> NDArray[np.int32]:
    """Sample from a provided 'values' array instead of the range [0, n), respecting the provided constraints.

    This function is to 'randint_constrained' what 'choice' is to 'randint'.

    Notes:
      - `con_values` and `con_indices` can be constructed using to_numpy_constraints(constraints, n), and
        `con_membership` using to_numpy_membership(con_indices, m, n)
      - `con_indices` refers to values of the `values` array, not indices into it.

    A constraint is unmet while it still needs items to reach its min_count. While there are unmet constraints, and the
    remaining draws can still meet them all, only members of unmet constraints can be drawn.

    A draw therefore works in 1 of 2 ways, which give the same item and use the same random number:

      - While those members are few compared with `n`, the draw visits only them. This way is never used with `eager`.
      - Otherwise, `randint_constrained` scores all `n` items by how much each one helps to meet the constraints. It
        then also does the remaining draws of the call.

    Args:
        n: (np.int32) specify the 'encompassing range' [0, n) from which 'values' are drawn and to which
            `con_indices` are restricted.
        values: (NDArray[np.int32]) The array of values to sample from, in ascending order and without duplicates.
            Any other order gives wrong samples. Nothing checks the order, to save time in each call.
        k: (np.int32) The number of samples to draw.
        p: (NDArray[np.float32]) The probabilities associated with each value. If provided with a (0,)-sized array,
            uniform sampling is used.  The constant 'P_UNIFORM' can be used for this purpose.
        rng_state: (NDArray[np.uint64]) The RNG state used (and updated in-place) for sampling.
        con_values: 2D array (m, 2) with min_count and max_count for each constraint              (never modified!)
        con_indices: 1D array with constraint indices in the format described in _constraints.py  (never modified!)
        con_membership: 1D array with the constraints of each item in [0, n)                      (never modified!)
        eager: if True, the algorithm will try to satisfy as many constraints as early as possible; in some cases
            increasing the probability of finding a feasible solution, albeit at the cost of sampling diversity
            and adherence to the provided p-values.
        k_context: total number of samples, including the k of this call and any that later calls will draw,
            that must together satisfy the constraints.  This informs the algorithm about the urgency of
            fulfilling constraints, giving it potentially more liberty to pick from a wider range of samples and
            with potentially higher p-values.

                      Two cases:
                        a) <=k (for example -1):  the algorithm assumes k_context = k
                        b) >k:                    the algorithm knows that more samples will be drawn later.

    Returns:
        (NDArray[np.int32]) The array of samples, size (k,), taken from the provided 'values' array.
    """
    # --- argument handling ----------------------
    if not ((p.size == 0) or (p.size == values.size)):
        raise ValueError(f"p array size should be either 0 or same size as 'values' ({values.size}). [here: {p.size}]")
    if k > values.size:
        raise ValueError(f"Cannot sample k={k} values from 'values' array of size {values.size} without replacement.")
    if p.size == 0:
        p = np.ones(values.size, dtype=np.float32)
    k_context = max(k, k_context)

    # --- initialize -----------------------------
    p_max = _find_largest_probability(p)
    samples = np.empty(k, dtype=np.int32)
    n_drawn = np.int32(0)
    is_drawn = np.zeros(values.size, dtype=np.bool_)  # is_drawn[i] tells whether values[i] was drawn
    con_values_working = con_values.copy()  # each draw lowers the counts of its constraints

    # --- draw from members of unmet constraints -
    # with eager, only the items with the highest score can be drawn, and only randint_constrained finds those
    while n_drawn < k and not eager:
        n_members = _count_members_of_unmet_constraints(con_values_working, con_indices)
        if n_members == 0 or n_members > n * _MAX_VISITED_MEMBERS_FRACTION:
            break
        position = _draw_member_position(
            values=values,
            p=p,
            p_max=p_max,
            rng_state=rng_state,
            con_values=con_values_working,
            con_indices=con_indices,
            con_membership=con_membership,
            is_drawn=is_drawn,
            k_remaining=np.int32(k_context - n_drawn),
        )
        if position == -1:
            break  # the remaining draws cannot meet every constraint, which only randint_constrained handles

        item = values[position]
        samples[n_drawn] = item
        n_drawn += 1
        is_drawn[position] = True
        _np_con_subtract_drawn_item(con_values_working, con_membership, item)

    # --- draw the rest from all items -----------
    if n_drawn < k:
        p_full = np.zeros(n, dtype=np.float32)  # p_full[item] is the probability of each item in [0, n)
        p_full[values] = p
        is_forbidden = np.ones(n, dtype=np.bool_)  # an item is forbidden if it is not in `values`, or was drawn already
        is_forbidden[values] = is_drawn
        samples[n_drawn:] = randint_constrained(
            n=n,
            k=np.int32(k - n_drawn),
            p=p_full,
            rng_state=rng_state,
            con_values=con_values_working,
            con_indices=con_indices,
            con_membership=con_membership,
            i_forbidden=np.flatnonzero(is_forbidden).astype(np.int32),
            eager=eager,
            k_context=np.int32(k_context - n_drawn),
        )

    # --- done -----------------------------------
    return samples


# ==================================================================================================
#  Helpers
# ==================================================================================================
@lazy_njit(f"int64(int32[:, ::1], {READONLY_INT32_ARRAY_TYPE})", fastmath=True, cache=True)
def _count_members_of_unmet_constraints(con_values: NDArray[np.int32], con_indices: NDArray[np.int32]) -> int:
    """Return the summed number of members of all unmet constraints; an item in 2 of them counts twice.

    `con_values` holds how many items each constraint still needs and can still take.
    """
    n_members = 0
    for i_con in range(con_values.shape[0]):
        if _np_con_min_value(con_values, np.int32(i_con)) > 0:
            n_members += _np_con_indices(con_indices, np.int32(i_con)).size
    return n_members


@lazy_njit(
    f"int64(int32[::1], float32[::1], float32, uint64[::1], int32[:, ::1], {READONLY_INT32_ARRAY_TYPE}, "
    f"{READONLY_INT32_ARRAY_TYPE}, boolean[::1], int32)",
    fastmath=True,
    cache=True,
)
def _draw_member_position(
    values: NDArray[np.int32],
    p: NDArray[np.float32],
    p_max: np.float32,
    rng_state: NDArray[np.uint64],
    con_values: NDArray[np.int32],
    con_indices: NDArray[np.int32],
    con_membership: NDArray[np.int32],
    is_drawn: NDArray[np.bool_],
    k_remaining: np.int32,
) -> int:
    """Draw 1 member of the unmet constraints, and return its position in `values`.

    This draws the same item that `randint_constrained` would draw from all items. A member can be drawn when it:

      - is in `values`;
      - was not drawn earlier in the same call;
      - is allowed by the constraints, as `_is_allowed_by_constraints` checks.

    Args:
        values: The items to sample from, in ascending order.
        p: The probability of each item in `values`; unlike in `choice_constrained`, it must not be empty.
        p_max: The largest probability in `p`.
        rng_state: The RNG state, updated in-place only when a member is drawn.
        con_values: How many items each constraint still needs and can still take, after the earlier draws.
        con_indices: The items of each constraint.
        con_membership: The constraints of each item.
        is_drawn: Whether each item in `values` was drawn earlier in the same call.
        k_remaining: How many draws, including this one, are left to meet every constraint.

    Returns:
        The position in `values` of the drawn item, or -1 when no member can be drawn.
    """
    # --- find the members that can be drawn -----
    score_threshold = _compute_score_threshold(con_values, k_remaining)
    positions = np.empty(_count_members_of_unmet_constraints(con_values, con_indices), dtype=np.int32)
    n_found = 0
    for i_con in range(con_values.shape[0]):
        if _np_con_min_value(con_values, np.int32(i_con)) > 0:
            for item in _np_con_indices(con_indices, np.int32(i_con)):
                if _is_allowed_by_constraints(item, con_values, con_membership, score_threshold):
                    position = np.searchsorted(values, item)
                    is_in_values = position < values.size and values[position] == item
                    if is_in_values and not is_drawn[position]:
                        positions[n_found] = position
                        n_found += 1
    if n_found == 0:
        return -1

    # --- draw 1 of them -------------------------
    # randint1 picks the item at which the running float32 sum of the probabilities reaches a random value. Rounding
    # makes that sum depend on the order of the items.
    #
    # With each item once and in ascending order, the sums equal those in randint_constrained, where every item that
    # cannot be drawn has probability 0.
    positions = np.unique(positions[:n_found])
    p_aug = _augment_probabilities(p[positions], p_max)
    return positions[randint1(n=np.int32(positions.size), p=p_aug, rng_state=rng_state)]


@lazy_njit(f"boolean(int32, int32[:, ::1], {READONLY_INT32_ARRAY_TYPE}, int32)", fastmath=True, cache=True)
def _is_allowed_by_constraints(
    item: np.int32,
    con_values: NDArray[np.int32],
    con_membership: NDArray[np.int32],
    score_threshold: np.int32,
) -> np.bool_:
    """Return whether the constraints allow drawing `item`.

    They do when the item is in at least `score_threshold` unmet constraints, and in no constraint that already has
    its max_count of items. `con_values` holds how many items each constraint still needs and can still take.
    """
    score = 0
    for i_con in _np_con_membership_compiled(con_membership, item):
        if _np_con_max_value(con_values, i_con) <= 0:
            return np.False_
        if _np_con_min_value(con_values, i_con) > 0:
            score += 1
    return score >= score_threshold
