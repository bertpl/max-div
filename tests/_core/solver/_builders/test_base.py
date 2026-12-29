import numpy as np
import pytest

from max_div._core.distance_storage import DistanceStorageType
from max_div._core.metrics import DistanceMetric
from max_div._core.problem import MaxDivProblem
from max_div._core.solver._builders import MaxDivSolverBuilder, ParallelMaxDivSolverBuilder, SolverBuilderBase


def _problem() -> MaxDivProblem:
    """Return a problem with n=20 and k=5."""
    return MaxDivProblem.new(np.random.default_rng(20260926).random((20, 3)).astype(np.float32), k=5)


# ==================================================================================================
#  with_initial_selection
# ==================================================================================================
@pytest.mark.parametrize("builder_class", [MaxDivSolverBuilder, ParallelMaxDivSolverBuilder])
@pytest.mark.parametrize(
    "indices, message",
    [
        ([0, 1, 2, 3], "exactly k=5 indices; got 4"),
        ([0, 1, 2, 3, 20], "Index 20 lies outside the population of n=20 items"),
        ([0, 1, 2, 3, 3], "Index 3 appears more than once"),
    ],
)
def test_with_initial_selection_rejects_a_selection_that_does_not_fit_when_called(
    builder_class: type[SolverBuilderBase], indices: list[int], message: str
):
    """The builder knows n and k, so every check runs when the selection is given, not when the solve starts."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match=message):
        builder_class(_problem()).with_initial_selection(indices)


# ==================================================================================================
#  with_distance_storage
# ==================================================================================================
@pytest.mark.parametrize("builder_class", [MaxDivSolverBuilder, ParallelMaxDivSolverBuilder])
def test_a_later_with_distance_storage_call_replaces_the_storage_types_per_distance(
    builder_class: type[SolverBuilderBase],
):
    """A later call without `per_distance` removes the earlier `per_distance`, so its unused metric raises no error."""
    # --- arrange ----------------------
    builder = builder_class(_problem())
    builder.with_distance_storage(
        DistanceStorageType.LAZY, per_distance={DistanceMetric.l1_manhattan(): DistanceStorageType.FULL_MATRIX}
    )
    with pytest.raises(ValueError, match="per_distance names metrics that this solve does not use: L1"):
        builder._decide_distance_storage_plan(are_adopted_arrays_copied=False)

    # --- act --------------------------
    builder.with_distance_storage(DistanceStorageType.LAZY)

    # --- assert -----------------------
    plan = builder._decide_distance_storage_plan(are_adopted_arrays_copied=False)
    assert str(plan.distance_storage) == "lazy (L2)"
