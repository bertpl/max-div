"""Pin the contracts that every strategy must honor when it hands items to the SolverState.

`add`/`add_many`/`remove`/`remove_many` run every swap iteration and deliberately carry no
range or duplicate checks (see their docstrings); the first test enforces those preconditions on
everything the strategies actually emit, by instrumenting the mutation methods and running
each preset end to end.  The other tests pin that every swap strategy removes only from the
removal candidates that the swap base class hands it.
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

# one factory per swap strategy that max-div defines; the strategies swap several items at once where they can
_SWAP_STRATEGY_FACTORIES: dict[type[SwapBasedOptimizationStrategy], Callable[[], SwapBasedOptimizationStrategy]] = {
    OptimRandomSwaps: OptimizationStrategy.random_swaps,
    OptimGuidedSwaps: lambda: OptimizationStrategy.guided_swaps(max_swap_size=3),
    OptimSmartSwaps: lambda: OptimizationStrategy.smart_swaps(swap_size_max=4, nc_remove_max=4, nc_add_max=4),
}


# ==================================================================================================
#  Mutation preconditions
# ==================================================================================================
def _checked(method_name: str, violations: list[str]):
    """Return a wrapper of the named SolverState method that records precondition violations."""
    original = getattr(SolverState, method_name)

    def checked(self: SolverState, indices_or_index, *args, **kwargs) -> None:
        indices = np.atleast_1d(np.asarray(indices_or_index))
        if indices.size and (indices.min() < 0 or indices.max() >= self.n):
            violations.append(f"{method_name}: out of range {indices.tolist()}")
        if len(np.unique(indices)) != len(indices):
            violations.append(f"{method_name}: duplicates {indices.tolist()}")
        return original(self, indices_or_index, *args, **kwargs)

    return checked


@pytest.mark.parametrize("preset", [SolverPreset.RANDOM, SolverPreset.GUIDED, SolverPreset.SMART])
@pytest.mark.parametrize("constrained", [False, True], ids=["unconstrained", "constrained"])
def test_strategies_emit_in_range_duplicate_free_batches(monkeypatch, preset: SolverPreset, constrained: bool):
    """Every index batch a strategy hands the state is in range and duplicate-free."""
    # --- arrange ----------------------
    violations: list[str] = []
    for method_name in ("add", "add_many", "remove", "remove_many"):
        monkeypatch.setattr(SolverState, method_name, _checked(method_name, violations))
    vectors = np.random.default_rng(0).random((60, 3)).astype(np.float32)
    constraints = [Constraint(int_set=set(range(20)), min_count=3, max_count=8)] if constrained else None
    problem = MaxDivProblem.new(vectors, k=12, constraints=constraints)

    # --- act --------------------------
    solution = MaxDivSolverBuilder(problem).with_preset(iterations(200), preset=preset).build().solve(verbosity=0)

    # --- assert -----------------------
    assert violations == []
    assert len(set(solution.i_selected.tolist())) == 12


# ==================================================================================================
#  Removal candidates
# ==================================================================================================
def _max_div_subclasses(cls: type) -> set[type]:
    """Return every subclass of `cls` that max-div defines, at any depth; test-defined subclasses are left out."""
    subclasses = set()
    for subclass in cls.__subclasses__():
        if subclass.__module__.startswith("max_div."):
            subclasses.add(subclass)
        subclasses |= _max_div_subclasses(subclass)
    return subclasses


def test_removal_contract_covers_every_swap_strategy():
    """The removal-candidates test below runs every swap strategy that max-div defines."""
    # --- act / assert -----------------
    assert set(_SWAP_STRATEGY_FACTORIES) == _max_div_subclasses(SwapBasedOptimizationStrategy)


@pytest.mark.parametrize("strategy_class", list(_SWAP_STRATEGY_FACTORIES), ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("constrained", [False, True], ids=["unconstrained", "constrained"])
def test_swap_strategies_remove_only_removal_candidates(
    monkeypatch, strategy_class: type[SwapBasedOptimizationStrategy], constrained: bool
):
    """Every item that a swap strategy removes, for real or on trial, is among the removal candidates of its swap."""
    # --- arrange ----------------------
    candidates_per_swap: list[set[int]] = []
    violations: list[str] = []
    original_removal_candidates = SwapBasedOptimizationStrategy._removal_candidates

    def recorded_removal_candidates(self: SwapBasedOptimizationStrategy, state: SolverState):
        candidates = original_removal_candidates(self, state)
        candidates_per_swap.append(set(candidates.tolist()))
        return candidates

    def checked(method_name: str):
        original = getattr(SolverState, method_name)

        def checked_method(self: SolverState, indices_or_index, *args, **kwargs):
            if candidates_per_swap:  # the initialization step runs before the first swap
                outside = set(np.atleast_1d(indices_or_index).tolist()) - candidates_per_swap[-1]
                if outside:
                    violations.append(f"{method_name}: {sorted(outside)}")
            return original(self, indices_or_index, *args, **kwargs)

        return checked_method

    monkeypatch.setattr(SwapBasedOptimizationStrategy, "_removal_candidates", recorded_removal_candidates)
    for method_name in ("remove", "remove_many", "score_after_removal"):
        monkeypatch.setattr(SolverState, method_name, checked(method_name))
    vectors = np.random.default_rng(0).random((60, 3)).astype(np.float32)
    constraints = [Constraint(int_set=set(range(20)), min_count=3, max_count=8)] if constrained else None
    problem = MaxDivProblem.new(vectors, k=12, constraints=constraints)
    strategy = _SWAP_STRATEGY_FACTORIES[strategy_class]()
    builder = MaxDivSolverBuilder(problem).add_solver_step(OptimizationStep(strategy, iterations(200)))

    # --- act --------------------------
    builder.with_seed(0).build().solve(verbosity=0)

    # --- assert -----------------------
    assert len(candidates_per_swap) == 200
    assert violations == []
