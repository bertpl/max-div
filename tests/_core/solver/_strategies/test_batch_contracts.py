"""Pin the contracts that strategies must honor when they hand items to the SolverState.

`add`/`add_many`/`remove`/`remove_many` run every swap iteration and deliberately carry no
range or duplicate checks (see their docstrings); `test_strategies_emit_in_range_duplicate_free_batches`
enforces that every index batch the strategies actually emit is in range and duplicate-free, by
instrumenting the mutation methods and running each preset end to end.

`test_swap_strategies_remove_only_removal_candidates` pins that every swap strategy removes, or
scores for removal, only items that `SwapBasedOptimizationStrategy._removal_candidates` returned
for its swap.
"""

from collections.abc import Callable

import numpy as np
import pytest

from max_div._core.constraints import Constraint
from max_div._core.problem import MaxDivProblem
from max_div._core.solver import MaxDivSolverBuilder
from max_div._core.solver._duration import iterations
from max_div._core.solver._presets import SolverPreset
from max_div._core.solver._solver_state import SolverState
from max_div._core.solver._solver_step import OptimizationStep
from max_div._core.solver._strategies import OptimizationStrategy
from max_div._core.solver._strategies._optimization._base import SwapBasedOptimizationStrategy
from max_div._core.solver._strategies._optimization._optim_guided_swaps import OptimGuidedSwaps
from max_div._core.solver._strategies._optimization._optim_random_swaps import OptimRandomSwaps
from max_div._core.solver._strategies._optimization._optim_smart_swaps import OptimSmartSwaps

# This dict maps each swap strategy that max-div defines to a factory that builds it with a maximum swap size above 1
# where the strategy supports one, so that the removal-candidates test also covers swaps that remove several items.
_SWAP_STRATEGY_FACTORIES: dict[type[SwapBasedOptimizationStrategy], Callable[[], SwapBasedOptimizationStrategy]] = {
    OptimRandomSwaps: OptimizationStrategy.random_swaps,
    OptimGuidedSwaps: lambda: OptimizationStrategy.guided_swaps(max_swap_size=3),
    OptimSmartSwaps: lambda: OptimizationStrategy.smart_swaps(swap_size_max=4, nc_remove_max=4, nc_add_max=4),
}


# ==================================================================================================
#  Mutation preconditions
# ==================================================================================================
def _checked(method_name: str, find_violations: Callable[[SolverState, np.ndarray], list[str]], violations: list[str]):
    """Return a wrapper of the named SolverState method that records the violations that `find_violations` reports."""
    original = getattr(SolverState, method_name)

    def checked(self: SolverState, indices_or_index, *args, **kwargs):
        indices = np.atleast_1d(np.asarray(indices_or_index))
        violations.extend(f"{method_name}: {violation}" for violation in find_violations(self, indices))
        return original(self, indices_or_index, *args, **kwargs)

    return checked


def _precondition_violations(state: SolverState, indices: np.ndarray) -> list[str]:
    """Return the out-of-range and duplicate violations in a batch of indices."""
    found = []
    if indices.size and (indices.min() < 0 or indices.max() >= state.n):
        found.append(f"out of range {indices.tolist()}")
    if len(np.unique(indices)) != len(indices):
        found.append(f"duplicates {indices.tolist()}")
    return found


@pytest.mark.parametrize("preset", [SolverPreset.RANDOM, SolverPreset.GUIDED, SolverPreset.SMART])
@pytest.mark.parametrize("is_constrained", [False, True], ids=["unconstrained", "constrained"])
def test_strategies_emit_in_range_duplicate_free_batches(monkeypatch, preset: SolverPreset, is_constrained: bool):
    """Every index batch a strategy hands the state is in range and duplicate-free."""
    # --- arrange ----------------------
    violations: list[str] = []
    for method_name in ("add", "add_many", "remove", "remove_many"):
        monkeypatch.setattr(SolverState, method_name, _checked(method_name, _precondition_violations, violations))
    vectors = np.random.default_rng(0).random((60, 3)).astype(np.float32)
    constraints = [Constraint(int_set=set(range(20)), min_count=3, max_count=8)] if is_constrained else None
    problem = MaxDivProblem.new(vectors, k=12, constraints=constraints)

    # --- act --------------------------
    solution = MaxDivSolverBuilder(problem).with_preset(iterations(200), preset=preset).build().solve(verbosity=0)

    # --- assert -----------------------
    assert violations == []
    assert len(set(solution.i_selected.tolist())) == 12


# ==================================================================================================
#  Removal candidates
# ==================================================================================================
def _subclasses_defined_in_max_div(cls: type) -> set[type]:
    """Return every subclass of `cls` that max-div defines, at any depth."""
    subclasses = set()
    for subclass in cls.__subclasses__():
        if subclass.__module__.startswith("max_div."):
            subclasses.add(subclass)
        subclasses |= _subclasses_defined_in_max_div(subclass)
    return subclasses


def test_swap_strategy_factories_cover_every_swap_strategy():
    """`test_swap_strategies_remove_only_removal_candidates` runs every swap strategy that max-div defines."""
    # --- act / assert -----------------
    assert set(_SWAP_STRATEGY_FACTORIES) == _subclasses_defined_in_max_div(SwapBasedOptimizationStrategy)


@pytest.mark.parametrize("strategy_class", list(_SWAP_STRATEGY_FACTORIES), ids=lambda cls: cls.__name__)
@pytest.mark.parametrize(
    "constraints, k",
    [
        pytest.param([], 12, id="unconstrained"),
        pytest.param([Constraint(int_set=set(range(20)), min_count=3, max_count=8)], 12, id="constrained"),
        # items 0 and 1 are required, so while every constraint is satisfied, k = 4 leaves 2 removal candidates. That
        # is fewer than the largest swap size and the largest number of removal candidates (nc_remove_max) that
        # _SWAP_STRATEGY_FACTORIES sets, so this case checks that a strategy removes only removal candidates even when
        # there are fewer of them than it asks for
        pytest.param(
            [
                Constraint(int_set={0, 1}, min_count=2, max_count=2),
                Constraint(int_set=set(range(20)), min_count=3, max_count=4),
            ],
            4,
            id="required items",
        ),
    ],
)
def test_swap_strategies_remove_only_removal_candidates(
    monkeypatch, strategy_class: type[SwapBasedOptimizationStrategy], constraints: list[Constraint], k: int
):
    """Every item that a swap strategy removes, or scores for removal, is among the removal candidates of its swap."""
    # --- arrange ----------------------
    candidates_per_swap: list[set[int]] = []
    violations: list[str] = []
    original_removal_candidates = SwapBasedOptimizationStrategy._removal_candidates

    def record_removal_candidates(self: SwapBasedOptimizationStrategy, state: SolverState):
        """Return the removal candidates unchanged, and record them as the current swap's candidates."""
        candidates = original_removal_candidates(self, state)
        candidates_per_swap.append(set(candidates.tolist()))
        return candidates

    def removal_candidate_violations(state: SolverState, indices: np.ndarray) -> list[str]:
        """Return the indices that lie outside the current swap's removal candidates."""
        if not candidates_per_swap:
            # no removal candidates are recorded yet: these removals come from the initialization step, which runs
            # before the first swap
            return []
        else:
            outside = set(indices.tolist()) - candidates_per_swap[-1]
            if outside:
                return [str(sorted(outside))]
            else:
                return []

    monkeypatch.setattr(SwapBasedOptimizationStrategy, "_removal_candidates", record_removal_candidates)
    for method_name in ("remove", "remove_many", "score_after_removal"):
        monkeypatch.setattr(SolverState, method_name, _checked(method_name, removal_candidate_violations, violations))
    vectors = np.random.default_rng(0).random((60, 3)).astype(np.float32)
    problem = MaxDivProblem.new(vectors, k=k, constraints=constraints)
    strategy = _SWAP_STRATEGY_FACTORIES[strategy_class]()
    builder = MaxDivSolverBuilder(problem).add_solver_step(OptimizationStep(strategy, iterations(200)))

    # --- act --------------------------
    builder.with_seed(0).build().solve(verbosity=0)

    # --- assert -----------------------
    assert len(candidates_per_swap) == 200
    assert violations == []
