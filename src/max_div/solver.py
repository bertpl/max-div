"""Public API for building and running Maximum Diversity solvers."""

from ._core._warnings import DistanceStorageWarning, ParallelSolvingWarning, SolverBudgetWarning
from ._core.distance_storage import DistanceStorageType
from ._core.numba_precompile import numba_precompile
from ._core.solver import (
    ConstraintPenalty,
    InitializationStrategy,
    MaxDivSolver,
    MaxDivSolverBuilder,
    OptimizationStrategy,
    ParallelMaxDivSolution,
    ParallelMaxDivSolver,
    ParallelMaxDivSolverBuilder,
    SolverPreset,
    TargetDuration,
    TargetIterationCount,
    TargetTimeDuration,
    Verbosity,
    WorkerConfig,
    WorkerGroupChange,
    WorkerSummary,
    hours,
    iterations,
    minutes,
    seconds,
)

__all__ = [
    "ConstraintPenalty",
    "DistanceStorageType",
    "DistanceStorageWarning",
    "InitializationStrategy",
    "MaxDivSolver",
    "MaxDivSolverBuilder",
    "OptimizationStrategy",
    "ParallelMaxDivSolution",
    "ParallelMaxDivSolver",
    "ParallelMaxDivSolverBuilder",
    "ParallelSolvingWarning",
    "SolverBudgetWarning",
    "SolverPreset",
    "TargetDuration",
    "TargetIterationCount",
    "TargetTimeDuration",
    "Verbosity",
    "WorkerConfig",
    "WorkerGroupChange",
    "WorkerSummary",
    "hours",
    "iterations",
    "minutes",
    "numba_precompile",
    "seconds",
]


# --- module patching ---------------------------------------------------------
# This ensures that the user sees all re-exported names as belonging to this module, rather than their original
from max_div._core._utils.api import patch_modules

patch_modules(globals(), __all__, __name__)
del patch_modules
