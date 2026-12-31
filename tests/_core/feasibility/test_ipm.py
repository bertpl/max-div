import mmap

import numpy as np
import pytest
from scipy.optimize import linprog

from max_div._core.constraints import Constraint, to_numpy_constraints
from max_div._core.feasibility.evaluation import certified_bound, clamp_admissible
from max_div._core.feasibility.indexing import build_item_constraint_csr
from max_div._core.feasibility.ipm import RelaxationSolution, _adjust_marginals_to_sum_k, solve_relaxation


# ==================================================================================================
#  Helpers
# ==================================================================================================
def _arrays(cons: list[Constraint], n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert constraints to (con_min, con_max, con_indices) as the solver ingests them."""
    con_values, con_indices = to_numpy_constraints(cons, n)
    return con_values[:, 0].astype(np.int64), con_values[:, 1].astype(np.int64), con_indices


def _random_instance(seed: int) -> tuple[int, int, list[Constraint]]:
    """Generate a small random instance with overlapping constraints (feasible or not)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 13))
    k = int(rng.integers(2, n - 1))
    m = int(rng.integers(2, 5))
    cons = []
    for _ in range(m):
        size = int(rng.integers(2, n))
        int_set = {int(j) for j in rng.choice(n, size=size, replace=False)}
        lo = int(rng.integers(0, min(k, len(int_set)) + 1))
        hi = int(rng.integers(lo, len(int_set) + 1))
        cons.append(Constraint(int_set=int_set, min_count=lo, max_count=hi))
    return n, k, cons


def _grid_instance() -> tuple[int, int, list[Constraint]]:
    """Return an instance that selects cells of a square grid, with a minimum count per row and per column.

    With this many constraints, the position of an array in memory can change the last bits of a Cholesky solve on
    macOS.
    """
    n_rows, n, k = 20, 400, 65
    cell_rows, cell_columns = np.divmod(np.arange(n), n_rows)
    int_sets = [
        set(np.flatnonzero(indices == i).tolist()) for indices in (cell_rows, cell_columns) for i in range(n_rows)
    ]
    return n, k, [Constraint(int_set=int_set, min_count=k // n_rows, max_count=k) for int_set in int_sets]


def _linprog_value(n: int, k: int, cons: list[Constraint], w_lin: np.ndarray) -> float:
    """Independently solve the linear-penalty relaxation with scipy's LP solver."""
    m = len(cons)
    a = np.zeros((m, n))
    for i, con in enumerate(cons):
        for j in con.int_set:
            a[i, j] = 1.0
    lo = np.array([con.min_count for con in cons], dtype=float)
    hi = np.array([con.max_count for con in cons], dtype=float)
    # variables x = (z, s_minus, s_plus); minimize w_lin . (s_minus + s_plus)
    c = np.concatenate([np.zeros(n), w_lin, w_lin])
    a_ub = np.block([[-a, -np.eye(m), np.zeros((m, m))], [a, np.zeros((m, m)), -np.eye(m)]])
    b_ub = np.concatenate([-lo, hi])
    a_eq = np.concatenate([np.ones(n), np.zeros(2 * m)]).reshape(1, -1)
    bounds = [(0.0, 1.0)] * n + [(0.0, None)] * (2 * m)
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[float(k)], bounds=bounds, method="highs")
    assert res.success
    return float(res.fun)


def _solve(n: int, k: int, cons: list[Constraint], w_lin: np.ndarray, w_quad: np.ndarray) -> RelaxationSolution:
    """Run the IPM on the given instance."""
    con_min, con_max, con_indices = _arrays(cons, n)
    return solve_relaxation(con_min, con_max, w_lin, w_quad, con_indices, n=n, k=k)


def _bound(sol: RelaxationSolution, n: int, k: int, cons: list[Constraint], w_lin, w_quad) -> float:
    """Clamp the solve's multipliers and evaluate the certified bound exactly."""
    con_min, con_max, con_indices = _arrays(cons, n)
    item_indptr, item_cons = build_item_constraint_csr(con_indices, n)
    lam_min = clamp_admissible(sol.lam_min, w_lin, w_quad)
    lam_max = clamp_admissible(sol.lam_max, w_lin, w_quad)
    return float(certified_bound(con_min, con_max, w_lin, w_quad, lam_min, lam_max, item_indptr, item_cons, k))


# ==================================================================================================
#  solve_relaxation
# ==================================================================================================
def test_pigeonhole_solved_exactly():
    """The two-disjoint-min-2-sets instance has relaxed optimum 2; the IPM must find it exactly."""
    # --- arrange ----------------------
    cons = [
        Constraint(int_set={0, 1}, min_count=2, max_count=2),
        Constraint(int_set={2, 3}, min_count=2, max_count=2),
    ]
    w = np.ones(2)

    # --- act --------------------------
    sol = _solve(4, 2, cons, w, np.zeros(2))

    # --- assert -----------------------
    assert sol.converged
    assert sol.value == pytest.approx(2.0, abs=1e-6)
    assert _bound(sol, 4, 2, cons, w, np.zeros(2)) == pytest.approx(2.0, abs=1e-6)
    # the analytic center of the symmetric optimal set: every marginal at 1/2
    assert sol.marginals == pytest.approx(np.full(4, 0.5), abs=1e-4)


@pytest.mark.parametrize("seed", range(8))
def test_linear_value_matches_linprog(seed: int):
    """On linear penalties the IPM value must agree with an independent LP solve."""
    # --- arrange ----------------------
    n, k, cons = _random_instance(seed)
    rng = np.random.default_rng(seed + 1000)
    w_lin = rng.uniform(0.5, 3.0, len(cons))

    # --- act --------------------------
    sol = _solve(n, k, cons, w_lin, np.zeros(len(cons)))

    # --- assert -----------------------
    assert sol.converged
    assert sol.value == pytest.approx(_linprog_value(n, k, cons, w_lin), abs=1e-6)


@pytest.mark.parametrize("seed", range(8))
def test_strong_duality_under_mixed_penalties(seed: int):
    """The exactly evaluated bound at the clamped multipliers must close the gap to the value."""
    # --- arrange ----------------------
    n, k, cons = _random_instance(seed)
    rng = np.random.default_rng(seed + 2000)
    w_lin = rng.uniform(0.0, 2.0, len(cons))
    w_quad = rng.uniform(0.0, 2.0, len(cons))
    w_quad[w_lin < 0.5] += 0.5  # keep every phi_i strictly increasing

    # --- act --------------------------
    sol = _solve(n, k, cons, w_lin, w_quad)
    bound = _bound(sol, n, k, cons, w_lin, w_quad)

    # --- assert -----------------------
    assert sol.converged
    assert bound <= sol.value + 1e-6  # weak duality, always
    assert bound == pytest.approx(sol.value, abs=1e-5)  # strong duality at the optimum


@pytest.mark.parametrize("seed", range(8))
def test_marginals_are_a_valid_fractional_selection(seed: int):
    """Marginals must lie in the box, sum to k, and respect the counts whenever the value is zero."""
    # --- arrange ----------------------
    n, k, cons = _random_instance(seed)
    w = np.ones(len(cons))

    # --- act --------------------------
    sol = _solve(n, k, cons, w, np.zeros(len(cons)))

    # --- assert -----------------------
    assert np.all(sol.marginals >= 0.0)
    assert np.all(sol.marginals <= 1.0)
    assert sol.marginals.sum() == pytest.approx(k, abs=1e-6)
    if sol.value < 1e-8:
        counts = np.array([sol.marginals[list(con.int_set)].sum() for con in cons])
        lo = np.array([con.min_count for con in cons])
        hi = np.array([con.max_count for con in cons])
        assert np.all(counts >= lo - 1e-5)
        assert np.all(counts <= hi + 1e-5)


def test_bound_matches_the_lp_value_on_an_infeasible_instance():
    """On an infeasible instance the certified bound equals the exact relaxation value."""
    # --- arrange ----------------------
    cons = [
        Constraint(int_set={0, 1}, min_count=2, max_count=2),
        Constraint(int_set={2, 3}, min_count=2, max_count=2),
        Constraint(int_set={1, 2, 4}, min_count=0, max_count=1),
    ]
    n, k = 6, 2
    w = np.ones(3)

    # --- act --------------------------
    sol = _solve(n, k, cons, w, np.zeros(3))
    bound = _bound(sol, n, k, cons, w, np.zeros(3))

    # --- assert -----------------------
    assert bound == pytest.approx(_linprog_value(n, k, cons, w), abs=1e-6)
    assert bound == pytest.approx(2.0, abs=1e-6)  # k=2 cannot fill two disjoint min-2 sets


def test_lp_feasible_integer_infeasible_has_zero_value():
    """Two disjoint 5-cycles with per-edge min-1 cover: fractionally feasible, so value and bound are 0."""
    # --- arrange ----------------------
    edges = [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 1) % 5) for i in range(5)]
    cons = [Constraint(int_set={a, b}, min_count=1, max_count=2) for a, b in edges]
    w = np.ones(10)

    # --- act --------------------------
    sol = _solve(10, 5, cons, w, np.zeros(10))

    # --- assert -----------------------
    assert sol.converged
    assert sol.value == pytest.approx(0.0, abs=1e-6)
    assert _bound(sol, 10, 5, cons, w, np.zeros(10)) <= 1e-6


def test_unconstrained_problem_returns_uniform_marginals():
    """With no constraints the relaxation's most interior optimum is the uniform selection."""
    # --- act --------------------------
    sol = solve_relaxation(
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0),
        np.empty(0),
        np.zeros(0, dtype=np.int32),
        n=6,
        k=3,
    )

    # --- assert -----------------------
    assert sol.converged
    assert sol.value == pytest.approx(0.0, abs=1e-9)
    assert sol.marginals == pytest.approx(np.full(6, 0.5), abs=1e-6)


def test_iteration_cap_reports_unconverged(monkeypatch):
    """Hitting the safety cap must be reported, while the outputs stay well-formed."""
    # --- arrange ----------------------
    from max_div._core.feasibility import ipm

    monkeypatch.setattr(ipm, "MAX_ITERATIONS", 1)
    cons = [Constraint(int_set={0, 1}, min_count=2, max_count=2)]

    # --- act --------------------------
    con_min, con_max, con_indices = _arrays(cons, n=4)
    sol = ipm.solve_relaxation(con_min, con_max, np.ones(1), np.zeros(1), con_indices, n=4, k=2)

    # --- assert -----------------------
    assert not sol.converged
    assert sol.iterations == 1
    assert np.all(sol.marginals >= 0.0)
    assert np.all(sol.marginals <= 1.0)


# ==================================================================================================
#  Reproducibility
# ==================================================================================================
def test_equal_calls_give_bit_identical_results():
    """Equal calls return the same bits, wherever their arrays sit in memory.

    The last bits of a result can decide which of several interchangeable items a solve selects.  The "Reproducibility"
    section in the docstring of the `ipm` module gives the rules that keep the results bit-identical.
    """
    # --- arrange ----------------------
    n, k, cons = _grid_instance()
    w_lin, w_quad = np.ones(len(cons)), np.zeros(len(cons))
    rng = np.random.default_rng(0)
    arrays_kept_alive = []

    # --- act --------------------------
    results = set()
    for _ in range(40):
        # small arrays of varying size, which stay allocated, move the arrays of the next call in memory
        arrays_kept_alive.extend(np.empty(size) for size in rng.integers(1, 125, size=50))
        sol = _solve(n, k, cons, w_lin, w_quad)
        results.add((sol.value, sol.iterations, *(a.tobytes() for a in (sol.marginals, sol.lam_min, sol.lam_max))))

    # --- assert -----------------------
    assert len(results) == 1


def test_cholesky_solves_work_in_place_on_page_aligned_arrays(monkeypatch):
    """The Cholesky functions get page-aligned arrays and work on them in place.

    Some linear algebra libraries give the same bits for every array position.  With such a library, comparing results
    can't detect a missing alignment or a copy, so this test checks the arrays themselves.
    """
    # --- arrange ----------------------
    from max_div._core.feasibility import ipm

    cho_factor, cho_solve = ipm.cho_factor, ipm.cho_solve
    array_pairs = []

    def _recording_cho_factor(matrix, **kwargs):
        """Call `cho_factor`, and record its input and output array."""
        factor = cho_factor(matrix, **kwargs)
        array_pairs.append((matrix, factor[0]))
        return factor

    def _recording_cho_solve(factor, rhs, **kwargs):
        """Call `cho_solve`, and record its input and output array."""
        solution = cho_solve(factor, rhs, **kwargs)
        array_pairs.append((rhs, solution))
        return solution

    monkeypatch.setattr(ipm, "cho_factor", _recording_cho_factor)
    monkeypatch.setattr(ipm, "cho_solve", _recording_cho_solve)
    n, k, cons = _grid_instance()

    # --- act --------------------------
    _solve(n, k, cons, np.ones(len(cons)), np.zeros(len(cons)))

    # --- assert -----------------------
    assert array_pairs
    for given_array, returned_array in array_pairs:
        assert given_array.ctypes.data % mmap.PAGESIZE == 0
        assert returned_array.ctypes.data == given_array.ctypes.data


# ==================================================================================================
#  _adjust_marginals_to_sum_k
# ==================================================================================================
def test_adjust_marginals_to_sum_k_repairs_a_wrong_sum():
    """Marginals whose sum misses k are shifted onto the sum-k simplex, each entry staying in [0, 1]."""
    # --- arrange ----------------------
    marginals = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)  # sums to 5.4 against k=3

    # --- act --------------------------
    repaired = _adjust_marginals_to_sum_k(marginals, k=3)

    # --- assert -----------------------
    assert repaired.sum() == pytest.approx(3.0, abs=1e-9)
    assert repaired.min() >= 0.0
    assert repaired.max() <= 1.0


def test_adjust_marginals_to_sum_k_leaves_a_correct_sum_unchanged():
    """Marginals already summing to k come back with their values (and sum) unchanged."""
    # --- arrange ----------------------
    marginals = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)

    # --- act --------------------------
    adjusted = _adjust_marginals_to_sum_k(marginals, k=3)

    # --- assert -----------------------
    np.testing.assert_allclose(adjusted, marginals, atol=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_marginals_sum_to_k_after_the_solve(seed: int):
    """The solve's returned marginals honor the documented sum-to-k contract exactly."""
    # --- arrange ----------------------
    n, k, cons = _random_instance(seed)
    w_lin = np.array([c.weight for c in cons], dtype=np.float64)
    w_quad = np.zeros(len(cons), dtype=np.float64)

    # --- act --------------------------
    sol = _solve(n, k, cons, w_lin, w_quad)

    # --- assert -----------------------
    assert sol.marginals.sum() == pytest.approx(float(k), abs=1e-8)


def test_adjust_marginals_clips_an_out_of_range_vector_even_when_the_sum_is_right():
    """A vector summing to k but leaving [0, 1] is clipped and re-adjusted, not returned as-is."""
    # --- arrange ----------------------
    marginals = np.array([1.2, -0.2, 1.0, 1.0], dtype=np.float64)  # sums to 3.0 == k, out of range

    # --- act --------------------------
    adjusted = _adjust_marginals_to_sum_k(marginals, k=3)

    # --- assert -----------------------
    assert adjusted.min() >= 0.0
    assert adjusted.max() <= 1.0
    assert adjusted.sum() == pytest.approx(3.0, abs=1e-9)
