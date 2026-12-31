"""A primal--dual interior-point method solves the relaxed feasibility problem exactly.

The problem: minimize the total penalty `sum of phi_i(shortfall_i) +
phi_i(excess_i)` over fractional selections `x in [0, 1]^n` with `sum(x) = k`, where each
constraint's penalty is `phi_i(t) = w_lin_i * t + w_quad_i * t^2` and shortfall/excess are slack
variables bounded below by the count constraints.  One solve yields three outputs:

- the optimal value: zero exactly when a fractional selection satisfies every constraint;
- the count-constraint multipliers `(lam_min, lam_max)`: after clamping, an infeasibility
  certificate whenever `certified_bound` evaluates positive (see `evaluation.py`);
- the interior optimizer `marginals`: the most-interior optimal fractional selection, read as
  per-item inclusion probabilities by randomized rounding.

The method is the standard Mehrotra predictor--corrector scheme on the equality standard form: the
stacked variable `(x, shortfall, excess, lower-surplus, upper-surplus)` with `2m + 1` equality
rows (two count blocks and the cardinality row) and simple bounds on the variables.  Every Newton
solve reduces to normal equations of size `2m + 1` (a dense block assembled by `_weighted_gram`;
everything else diagonal).  The standard form is deliberately chosen over the smaller
inequality-form reduction: with near-coinciding count bounds the latter's elimination diagonals
span too many decades for double precision, while the standard form converges on the same
instances.

Architecture: the iteration loop is plain Python + numpy/scipy — the solver runs a few dozen
iterations once per call, so control flow needs no compilation; only the O(n)/O(nnz) array passes
(count sums, score scatters, Gram assembly) are numba helpers, and the factorization is scipy's
Cholesky.

Reproducibility: equal inputs must give bit-identical results, because a solve with a fixed seed
must return the same selection every time.  Items that are interchangeable under the constraints
have equal marginals, so a difference of 1e-15 in a marginal is enough to change which of these
items `deterministic_round` (see `rounding.py`) selects.

The linear algebra libraries behind numpy and scipy don't guarantee bit-identical results: the last
bits of a result can depend on where its arrays sit in memory, which differs from call to call.
These rules keep the results bit-identical:

- **The input arrays of `cho_factor` and `cho_solve` start at a memory page**
  (`create_page_aligned_array`).  The libraries don't document which alignment is enough; a page is
  larger than the alignment that Accelerate, Apple's linear algebra library, needs.
- **`cho_factor` and `cho_solve` overwrite their input.**  Otherwise scipy first copies it to an
  array of its own, at any position.
- **Dot products and vector norms are written as sums:** `(a * b).sum()` and
  `np.sqrt((a * a).sum())`.  numpy computes a sum itself, and passes `a @ b` and `np.linalg.norm` on
  to a linear algebra library.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from max_div._core._utils import create_page_aligned_array
from max_div._core.jit import lazy_njit

from .evaluation import _item_scores
from .indexing import build_item_constraint_csr

# ==================================================================================================
#  Constants
# ==================================================================================================
TOLERANCE = 1e-8  # convergence: duality measure and relative primal/dual residual norms
MAX_ITERATIONS = 100  # safety cap; the path-following iteration count is a few dozen in practice
STEP_FRACTION = 0.995  # fraction of the largest positivity-preserving step actually taken
REGULARIZATION = 1e-10  # relative diagonal increase; keeps the factorization valid for duplicated constraints


# ==================================================================================================
#  RelaxationSolution
# ==================================================================================================
@dataclass(frozen=True)
class RelaxationSolution:
    """A `RelaxationSolution` carries the outputs of one relaxation solve.

    Attributes:
        value: the optimal total penalty of the relaxation; zero (up to tolerance) exactly when a
            fractional selection satisfies every constraint.
        marginals: the interior optimal fractional selection, one entry in [0, 1] per item,
            summing to `k` — the inclusion probabilities randomized rounding draws from.
        lam_min: the lower-count multipliers; with `lam_max` the inputs to an infeasibility
            certificate (clamp, then evaluate `certified_bound`).
        lam_max: the upper-count multipliers.
        iterations: the number of predictor--corrector iterations run.
        converged: whether the convergence tolerances were met within the iteration cap.  An
            unconverged solve still returns valid (merely less accurate) outputs — certificates
            in particular stay sound, because their bound is re-evaluated exactly.
    """

    value: float
    marginals: NDArray[np.float64]
    lam_min: NDArray[np.float64]
    lam_max: NDArray[np.float64]
    iterations: int
    converged: bool


# ==================================================================================================
#  njit helpers: the O(n)/O(nnz) array passes
# ==================================================================================================
@lazy_njit("float64[::1](int64[::1], int32[::1], float64[::1], int64)", cache=True)
def _fractional_counts(
    item_indptr: NDArray[np.int64], item_cons: NDArray[np.int32], x: NDArray[np.float64], m: int
) -> NDArray[np.float64]:
    """Return the per-constraint fractional counts `A x` (sum of x over each constraint's members).

    Args:
        item_indptr: item->constraint CSR offsets, as built by `build_item_constraint_csr`.
        item_cons: item->constraint CSR values — the constraints containing each item.
        x: fractional selection, one value per item.
        m: the number of constraints.
    """
    counts = np.zeros(m, dtype=np.float64)
    for j in range(x.shape[0]):
        for e in range(item_indptr[j], item_indptr[j + 1]):
            counts[item_cons[e]] += x[j]
    return counts


@lazy_njit("float64[:, ::1](int64[::1], int32[::1], float64[::1], int64)", cache=True)
def _weighted_gram(
    item_indptr: NDArray[np.int64], item_cons: NDArray[np.int32], d: NDArray[np.float64], m: int
) -> NDArray[np.float64]:
    """Assemble the weighted Gram matrix `A diag(d) A^T` as a dense m x m matrix.

    Item `j` contributes `d[j]` to entry `(i, l)` for every pair of constraints `i, l` containing
    it — the sum-of-squared-degrees pass that dominates the per-iteration cost on densely
    overlapping constraint families.

    Args:
        item_indptr: item->constraint CSR offsets, as built by `build_item_constraint_csr`.
        item_cons: item->constraint CSR values — the constraints containing each item.
        d: per-item weights.
        m: the number of constraints.
    """
    gram = np.zeros((m, m), dtype=np.float64)
    for j in range(item_indptr.shape[0] - 1):
        w = d[j]
        for e1 in range(item_indptr[j], item_indptr[j + 1]):
            i1 = item_cons[e1]
            for e2 in range(item_indptr[j], item_indptr[j + 1]):
                gram[i1, item_cons[e2]] += w
    return gram


# ==================================================================================================
#  solve_relaxation
# ==================================================================================================
def solve_relaxation(
    con_min: NDArray[np.int64],
    con_max: NDArray[np.int64],
    w_lin: NDArray[np.float64],
    w_quad: NDArray[np.float64],
    con_indices: NDArray[np.int32],
    n: int,
    k: int,
) -> RelaxationSolution:
    """Solve the relaxed feasibility problem to optimality.

    Args:
        con_min: per-constraint minimum counts.
        con_max: per-constraint maximum counts.
        w_lin: per-constraint linear penalty weights (>= 0).
        w_quad: per-constraint quadratic penalty weights (>= 0; not both zero per constraint).
        con_indices: the items of each constraint, as packed by `to_numpy_constraints`.
        n: the number of items.
        k: the selection size (0 < k < n).

    Returns:
        The solve's outputs; see `RelaxationSolution`.
    """
    item_indptr, item_cons = build_item_constraint_csr(con_indices, n)
    m = con_min.shape[0]
    big_n = n + 4 * m  # stacked variable: (x, shortfall, excess, lower-surplus, upper-surplus)
    i_x = slice(0, n)
    i_sm = slice(n, n + m)
    i_sp = slice(n + m, n + 2 * m)
    i_tm = slice(n + 2 * m, n + 3 * m)
    i_tp = slice(n + 3 * m, n + 4 * m)
    zeros_m = np.zeros(m)

    # objective: linear coefficients and diagonal quadratic coefficients, on the slack blocks only
    c = np.zeros(big_n)
    c[i_sm] = w_lin
    c[i_sp] = w_lin
    h = np.zeros(big_n)
    h[i_sm] = 2.0 * w_quad
    h[i_sp] = 2.0 * w_quad

    b = np.concatenate([con_min.astype(np.float64), con_max.astype(np.float64), [float(k)]])
    # Norms and dot products in this function are sums, not `np.linalg.norm` or `@`, for bit-identical
    # results: see "Reproducibility" in the module docstring.
    b_scale = 1.0 + float(np.sqrt((b * b).sum()))
    c_scale = 2.0 + float(np.sqrt((c * c).sum()))
    has_ub = np.zeros(big_n, dtype=np.bool_)
    has_ub[i_x] = True  # only the selection block is boxed above (by 1)

    def m_dot(z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the equality-row matrix: the two count blocks and the cardinality row."""
        ax = _fractional_counts(item_indptr, item_cons, z[i_x], m)
        return np.concatenate([ax + z[i_sm] - z[i_tm], ax - z[i_sp] + z[i_tp], [z[i_x].sum()]])

    def mt_dot(y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the equality-row matrix transposed."""
        y1, y2 = y[:m], y[m : 2 * m]
        out = np.empty(big_n)
        out[i_x] = _item_scores(item_indptr, item_cons, y1 + y2, zeros_m) + y[2 * m]
        out[i_sm] = y1
        out[i_sp] = -y2
        out[i_tm] = -y1
        out[i_tp] = y2
        return out

    # --- strictly interior start ----------------
    z = np.ones(big_n)
    z[i_x] = k / n
    v = np.where(has_ub, 1.0 - z, 1.0)  # upper-bound slack (dummy 1.0 where unboxed)
    r_lo = np.ones(big_n)  # duals of the lower bounds (z >= 0)
    q_ub = np.where(has_ub, 1.0, 0.0)  # duals of the upper bounds (x <= 1)
    y = np.zeros(2 * m + 1)  # duals of the equality rows

    # This array is page-aligned for reproducible results, and in Fortran order so that `cho_factor` can
    # overwrite it without a copy: see "Reproducibility" in the module docstring.  `cho_factor` destroys the
    # contents of the array, so every iteration must assign all entries again.
    s_mat = create_page_aligned_array((2 * m + 1, 2 * m + 1), order="F")

    iterations = 0
    converged = False
    for _ in range(MAX_ITERATIONS):
        iterations += 1

        # --- residuals + convergence test -------
        rp = b - m_dot(z)
        rd = c + h * z - mt_dot(y) - r_lo + q_ub
        ru = np.where(has_ub, 1.0 - z - v, 0.0)
        mu = ((z * r_lo).sum() + (v * q_ub)[has_ub].sum()) / (big_n + n)
        rp_norm = np.sqrt((rp * rp).sum())
        rd_norm = np.sqrt((rd * rd).sum())
        if mu < TOLERANCE and rp_norm / b_scale < TOLERANCE and rd_norm / c_scale < TOLERANCE:
            converged = True
            break

        # --- diagonal scaling + normal matrix ---
        d = 1.0 / (h + r_lo / z + np.where(has_ub, q_ub / v, 0.0))
        dx = d[i_x]
        gram = _weighted_gram(item_indptr, item_cons, dx, m)
        a_dx = _fractional_counts(item_indptr, item_cons, dx, m)
        s_mat[:m, :m] = gram + np.diag(d[i_sm] + d[i_tm])
        s_mat[:m, m : 2 * m] = gram
        s_mat[m : 2 * m, :m] = gram
        s_mat[m : 2 * m, m : 2 * m] = gram + np.diag(d[i_sp] + d[i_tp])
        s_mat[:m, 2 * m] = a_dx
        s_mat[m : 2 * m, 2 * m] = a_dx
        s_mat[2 * m, :m] = a_dx
        s_mat[2 * m, m : 2 * m] = a_dx
        s_mat[2 * m, 2 * m] = dx.sum()
        s_mat[np.diag_indices_from(s_mat)] += REGULARIZATION * (1.0 + np.abs(np.diag(s_mat)))
        # `overwrite_a` is needed for reproducible results, not for speed: without it, scipy works on a copy of
        # the matrix, which can be at any position in memory
        factor = cho_factor(s_mat, lower=True, overwrite_a=True, check_finite=False)

        def solve_newton(  # bind the iteration's state at definition time (B023)
            rc_lo: NDArray[np.float64],
            rc_ub: NDArray[np.float64],
            *,
            d: NDArray[np.float64] = d,
            rp: NDArray[np.float64] = rp,
            rd: NDArray[np.float64] = rd,
            ru: NDArray[np.float64] = ru,
            factor: tuple = factor,
            z: NDArray[np.float64] = z,
            v: NDArray[np.float64] = v,
            r_lo: NDArray[np.float64] = r_lo,
            q_ub: NDArray[np.float64] = q_ub,
        ) -> tuple:
            """Solve one Newton system at the given complementarity residual targets.

            The bound duals and the upper-bound slack eliminate against their product rows,
            leaving the normal equations in the equality duals; back-substitution recovers the
            variable step and the eliminated steps in order.
            """
            rhs_d = -rd + rc_lo / z - np.where(has_ub, (rc_ub - q_ub * ru) / v, 0.0)
            # `rhs_y` is page-aligned and overwritten for reproducible results, like `s_mat`
            rhs_y = create_page_aligned_array((2 * m + 1,))
            rhs_y[:] = rp - m_dot(d * rhs_d)
            dy = cho_solve(factor, rhs_y, overwrite_b=True, check_finite=False)
            dz = d * (mt_dot(dy) + rhs_d)
            dr = (rc_lo - r_lo * dz) / z
            dv = np.where(has_ub, ru - dz, 0.0)
            dq = np.where(has_ub, (rc_ub - q_ub * dv) / v, 0.0)
            return dz, dy, dr, dv, dq

        def max_steps(
            dz: NDArray[np.float64],
            dr: NDArray[np.float64],
            dv: NDArray[np.float64],
            dq: NDArray[np.float64],
            *,
            z: NDArray[np.float64] = z,
            v: NDArray[np.float64] = v,
            r_lo: NDArray[np.float64] = r_lo,
            q_ub: NDArray[np.float64] = q_ub,
        ) -> tuple[float, float]:
            """Return the primal/dual positivity-preserving step fractions for a direction."""

            def ratio(arr: NDArray[np.float64], darr: NDArray[np.float64]) -> float:
                neg = darr < 0.0
                return float((-arr[neg] / darr[neg]).min()) if neg.any() else np.inf

            a_pri = min(1.0, STEP_FRACTION * min(ratio(z, dz), ratio(v[has_ub], dv[has_ub])))
            a_dual = min(1.0, STEP_FRACTION * min(ratio(r_lo, dr), ratio(q_ub[has_ub], dq[has_ub])))
            return a_pri, a_dual

        # --- predictor --------------------------
        dz_a, _, dr_a, dv_a, dq_a = solve_newton(-z * r_lo, np.where(has_ub, -v * q_ub, 0.0))
        a_pri, a_dual = max_steps(dz_a, dr_a, dv_a, dq_a)
        mu_aff = (
            ((z + a_pri * dz_a) * (r_lo + a_dual * dr_a)).sum()
            + ((v + a_pri * dv_a) * (q_ub + a_dual * dq_a))[has_ub].sum()
        ) / (big_n + n)

        # --- centering weight + corrector -------
        sigma = min(1.0, (mu_aff / mu) ** 3)
        dz, dy, dr, dv, dq = solve_newton(
            sigma * mu - z * r_lo - dz_a * dr_a,
            np.where(has_ub, sigma * mu - v * q_ub - dv_a * dq_a, 0.0),
        )
        a_pri, a_dual = max_steps(dz, dr, dv, dq)

        # --- advance ----------------------------
        z += a_pri * dz
        v = np.where(has_ub, v + a_pri * dv, 1.0)
        y += a_dual * dy
        r_lo += a_dual * dr
        q_ub = np.where(has_ub, q_ub + a_dual * dq, 0.0)

    value = float((c * z).sum() + 0.5 * (h * z * z).sum())
    return RelaxationSolution(
        value=value,
        marginals=_adjust_marginals_to_sum_k(z[i_x], k),
        lam_min=np.maximum(y[:m], 0.0),
        lam_max=np.maximum(-y[m : 2 * m], 0.0),
        iterations=iterations,
        converged=converged,
    )


# ==================================================================================================
#  _adjust_marginals_to_sum_k
# ==================================================================================================
def _adjust_marginals_to_sum_k(marginals: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """Return the marginals clipped into [0, 1] and shifted so they sum to `k`.

    `RelaxationSolution.marginals` promises both properties — the sum is what
    `rounding.systematic_sample`'s correctness rests on — but the solve's iterate honors neither
    exactly, and an unconverged solve can miss the sum outright.  A bisection finds the constant
    shift whose clipped sum is `k`: the clipped sum is continuous and monotone in the shift, and
    a deficit-sized bracket always encloses the target, so the usual near-zero case converges in
    a few iterations.
    """

    def shifted(shift: float) -> NDArray[np.float64]:
        """Return the marginals moved by `shift` and re-clipped into [0, 1]."""
        return np.clip(marginals + shift, 0.0, 1.0)

    # a deficit-sized bracket always encloses the target: shifting by the full deficit gains at
    # least the deficit -- upward, the headroom above the marginals (n - sum, > deficit since
    # k < n) absorbs it; downward, the mass below (sum, > -deficit) does
    deficit = float(k - shifted(0.0).sum())  # measured on the clipped vector
    lo = -(abs(deficit) + 1e-15)
    hi = abs(deficit) + 1e-15

    # bisect until the sum is on target; the interval-width floor is the can't-improve backstop
    while True:
        shift = 0.5 * (lo + hi)
        total = float(shifted(shift).sum())
        if abs(total - k) <= 1e-9 or (hi - lo) <= 1e-15:
            return shifted(shift)
        if total < k:
            lo = shift
        else:
            hi = shift
