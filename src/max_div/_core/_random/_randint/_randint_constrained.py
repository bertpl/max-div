"""Numba-accelerated function for constrained sampling.

This function is roughly equivalent with randint, but supports constraints on the integers that it draws.
"""

import numpy as np
from numpy.typing import NDArray

from max_div._core.constraints.constraints import (
    _np_con_indices,
    _np_con_max_value,
    _np_con_min_value,
    _np_con_subtract_drawn_item,
)
from max_div._core.jit import READONLY_INT32_ARRAY_TYPE, lazy_njit

from ._randint import randint1

_SCORE_PENALTY_HARD_CONSTRAINT = np.int32(2**24)
_SCORE_PENALTY_ALREADY_SAMPLED = np.int32(2**30)

# The bits of a float32 infinity, read as an integer; the bits of a positive NaN are larger.
_FLOAT32_INFINITY_BITS = np.int32(0x7F800000)

# Pass as i_forbidden to randint_constrained when no integer is forbidden.
I_FORBIDDEN_NONE = np.empty(0, dtype=np.int32)


# ==================================================================================================
#  randint_constrained
# ==================================================================================================
@lazy_njit(f"int32[:](int32,int32[:,:],{READONLY_INT32_ARRAY_TYPE},int32[:],boolean)", fastmath=True, cache=True)
def _compute_score(
    n: np.int32,
    con_values: NDArray[np.int32],
    con_indices: NDArray[np.int32],
    already_sampled: NDArray[np.int32],
    hard_max_constraints: bool,
) -> NDArray[np.int32]:
    """Score each integer in `[0, n)` based on how sampling each integer helps toward satisfying the constraints.

      - if it helps achieve a min_count that is not satisfied yet:    +1
      - if it would violate a max_count that we already hit:          -1      if hard_max_constraints=False
                                                                      -2**24  if hard_max_constraints=True
      - if we already sampled it:                                     -2**30  if hard_max_constraints=True.

    The basic idea behind the scoring is that -if at all possible- integers with score <= 0 will not be sampled.

    Args:
        n: range to score [0, n)
        con_values: 2D array (m, 2) with min_count and max_count for each constraint
        con_indices: 1D array with constraint indices in the format described in _constraints.py
        already_sampled: 1D array of integers already sampled (negative values indicate no more samples)
        hard_max_constraints: if True, integers that would violate max_count constraints are heavily penalized

    Returns:
        array of scores for each integer
    """
    m = con_values.shape[0]

    # --- init -----------------------------------
    max_count_penalty = _SCORE_PENALTY_HARD_CONSTRAINT if hard_max_constraints else np.int32(1)
    scores = np.zeros(n, dtype=np.int32)

    # --- min_count / max_count ------------------
    for i_con in np.arange(m, dtype=np.int32):
        min_val = _np_con_min_value(con_values, i_con)
        max_val = _np_con_max_value(con_values, i_con)
        indices = _np_con_indices(con_indices, i_con)

        if min_val > 0:
            for idx in indices:
                scores[idx] += 1
        if max_val <= 0:
            for idx in indices:
                scores[idx] = max(
                    scores[idx] - max_count_penalty,
                    -_SCORE_PENALTY_ALREADY_SAMPLED + 1,  # avoid wrap-around + ensure -already_sampled_penalty is lower
                )

    # --- already sampled ------------------------
    for i in already_sampled:
        if i >= 0:  # negative values indicate end of valid samples
            scores[i] = -_SCORE_PENALTY_ALREADY_SAMPLED

    return scores


@lazy_njit(
    f"int32[::1](int32, int32, int32[:, ::1], {READONLY_INT32_ARRAY_TYPE}, {READONLY_INT32_ARRAY_TYPE}, uint64[::1], "
    "float32[::1], boolean, int32, int32[::1])",
    fastmath=True,
    cache=True,
)
def randint_constrained(  # noqa: C901 — case-dispatch structure is clearer un-split
    n: np.int32,
    k: np.int32,
    con_values: NDArray[np.int32],
    con_indices: NDArray[np.int32],
    con_membership: NDArray[np.int32],
    rng_state: NDArray[np.uint64],
    p: NDArray[np.float32],
    eager: bool,
    k_context: np.int32,
    i_forbidden: NDArray[np.int32],
) -> NDArray[np.int32]:
    """Generate `k` unique random integers from the range `[0, n)` while satisfying given constraints.

    Notes:
    * no guarantees are given that the solution will satisfy all constraints; a best-effort attempt will be made,
    with the probability of the result satisfying the constraints increasing the simpler & less strict the
    constraints are.

    * `randint_constrained` is essentially a version of randint that supports constraints.

    * This version is numba-accelerated and uses efficient numpy-based data structures, resulting in 10-100x speedup
      compared to equivalent pure-Python implementations.

    * `con_values` & `con_indices` can be obtained with `to_numpy_constraints`, and `con_membership` with
      `to_numpy_membership`.

    *  For benchmark results, see [here](../../../../benchmarks/internal/bm_randint_constrained.md)

    PRIORITIES that this algorithm adheres to:

     1) Provide exactly 'k' unique samples (no replacement)
     2) don't generate samples from i_forbidden   (can be used to indicate already sampled values)
     3) satisfy constraints
     4) don't sample from integers with p=0

    Args:
        n: range to sample from [0, n)
        k: number of unique samples to draw (no replacement)
        con_values: 2D array (m, 2) with min_count and max_count for each constraint              (never modified!)
        con_indices: 1D array with constraint indices in the format described in _constraints.py  (never modified!)
        con_membership: 1D array with the constraints of each integer in `[0, n)`                 (never modified!)
        p: target probabilities for each integer in `[0, n)`; an empty array (`P_UNIFORM`) gives uniform sampling
                                                                                                  (never modified!)
        rng_state: (2-element uint64 array) state for random number generation; updated in-place.
            (use new_rng_state(seed) to construct an initial state)            (modified in-place)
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

        i_forbidden: 1D array of integers in `[0, n)` that must not be sampled; an empty array (`I_FORBIDDEN_NONE`)
            forbids no integer                                                                   (never modified!)

    Returns:
        array of samples
    """
    # --- parameter validation -------------------
    n_forbidden = i_forbidden.shape[0]
    if k > (n - n_forbidden):
        if n_forbidden:
            raise ValueError(
                f"Cannot sample {k} unique integers from [0, {n}) when {n_forbidden} integers are forbidden."
                f"  ({k} > {n}-{n_forbidden})"
            )
        raise ValueError(f"Cannot sample {k} unique integers from [0, {n}). ({k} > {n})")

    # --- initialize -----------------------------
    if k_context < k:
        k_context = k
    samples = np.empty(k, dtype=np.int32)
    k_remaining = k_context

    # Make a copy of con_values to track current min/max counts
    con_values_working = con_values.copy()

    sample_idx = np.int32(0)

    # --- pre-process p --------------------------
    if p.size == 0:
        p_aug = np.ones(n, dtype=np.float32)
    else:
        p_aug = _augment_probabilities(p, _find_largest_probability(p))

    # --- sample ---------------------------------
    for _ in range(k):
        # --- score & thresholds -----------------

        # Get already sampled integers
        # (we include i_forbidden, since they're excluded from sampling, with equal priority as already sampled values)
        already_sampled = np.concatenate((samples[:sample_idx], i_forbidden)) if n_forbidden else samples[:sample_idx]

        # determine how much each integer would help us satisfy min_count constraints
        score = _compute_score(n, con_values_working, con_indices, already_sampled, True)

        # determine how much improvement we need to be able to satisfy all min_count constraints
        score_threshold = _compute_score_threshold(con_values_working, k_remaining)

        max_score = np.int32(-(2**30))
        for s in score:
            if s > max_score:
                max_score = s

        if max_score >= score_threshold:
            # at this point, it still seems possible to satisfy all min_count constraints with the
            # remaining # of samples we have.
            #  --> STRATEGY 1: focus on those samples that help us enough to satisfy all constraints with the
            #                  remaining # of samples we have, and do not sample from any of the others.
            if eager:
                # if eager, we only focus on those candidate samples with the highest score
                # (focus on 'best' samples, instead of 'good enough' samples)
                score_threshold = max_score
        else:
            # we cannot satisfy all constraints with the k remaining samples.
            #  --> STRATEGY 2: choose samples with best net effect (help achieve min_count vs not violating max_count),
            #                  still hard-excluding already sampled integers.
            score = _compute_score(n, con_values_working, con_indices, already_sampled, False)
            max_score = np.int32(-(2**30))
            for s in score:
                if s > max_score:
                    max_score = s
            score_threshold = max_score

        # --- sample according to strategy -------

        # zero out probabilities for scores below threshold  (there will always be at least 1 we don't zero out)
        p_mod = p_aug.copy()
        for i in range(n):
            if score[i] < score_threshold:
                p_mod[i] = np.float32(0.0)

        # sample one integer
        s = randint1(n=n, p=p_mod, rng_state=rng_state)

        # --- update stats -----------------------
        _np_con_subtract_drawn_item(con_values_working, con_membership, s)
        samples[sample_idx] = s
        sample_idx += 1
        k_remaining -= 1

    # --- done -----------------------------------
    return samples


# ==================================================================================================
#  Helpers, shared with choice_constrained
# ==================================================================================================
@lazy_njit("int32(int32[:, ::1], int32)", fastmath=True, cache=True)
def _compute_score_threshold(con_values: NDArray[np.int32], k_remaining: np.int32) -> np.int32:
    """Return how many unsatisfied min_counts the next sample must help to reach.

    This number is the average that the remaining samples must achieve to satisfy every min_count: the total number of
    samples that the constraints still need, divided by `k_remaining` and rounded up. The threshold is 0 when every
    min_count is satisfied.
    """
    total_score_needed = np.int32(0)
    for i_con in range(con_values.shape[0]):
        min_val = _np_con_min_value(con_values, np.int32(i_con))
        if min_val > 0:
            total_score_needed += min_val
    return np.int32((total_score_needed + k_remaining - 1) // k_remaining)  # ceil division


@lazy_njit("float32(float32[::1])", fastmath=True, cache=True)
def _find_largest_probability(p: NDArray[np.float32]) -> np.float32:
    """Return the largest value in `p`, which must hold no negative values, or 0 if `p` holds a NaN.

    All probabilities are NaN when the distances of a problem are so small that computing the probabilities
    overflows. Returning 0 then gives uniform sampling, as when all probabilities are 0.

    Non-negative floats have the same order as their bits read as integers. The maximum is taken over those integers,
    because LLVM vectorizes it for integers but not for floats.
    """
    p_bits = p.view(np.int32)
    largest_bits = np.int32(0)
    for i in range(p_bits.size):
        largest_bits = max(largest_bits, p_bits[i])
    if largest_bits > _FLOAT32_INFINITY_BITS:
        return np.float32(0.0)
    else:
        return np.int32(largest_bits).view(np.float32)


@lazy_njit("float32[::1](float32[::1], float32)", fastmath=True, cache=True)
def _augment_probabilities(p: NDArray[np.float32], p_max: np.float32) -> NDArray[np.float32]:
    """Return `p` with a small value added to each entry, so that no entry is 0.

    The constraints exclude items from a draw, and the items that remain must not all have probability 0.

    Args:
        p: The probabilities of all items, or of only some of them.
        p_max: The largest probability of all items, also when `p` holds only some of them. The added value is
            proportional to `p_max`. When `p_max` is 0, every entry becomes 1, which gives uniform sampling.
    """
    if p_max == 0.0:
        return np.ones(p.size, dtype=np.float32)
    else:
        return p + np.float32(1e-12 * p_max)
