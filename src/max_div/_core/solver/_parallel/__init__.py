"""Several worker processes solve one problem at once, and the best result wins.

Every worker reads the same distances and runs its own search.  The search varies between workers;
the objective does not, because comparing what they found needs one answer to which selection is
better.
"""

from ._coordinator import WorkerCoordinator
from ._exchange_interval_rule import (
    MIN_ITERATIONS_BETWEEN_EXCHANGES,
    ExchangeIntervalRule,
    FixedExchangeIntervalRule,
    SpeedAdaptiveExchangeIntervalRule,
)
from ._exchange_slot import GroupExchangeSlot
from ._executor import run_workers, solve_in_worker
from ._merge_schedule import (
    DEFAULT_GROUP_MERGE_RATE,
    GROUP_MERGE_RATE_BOUNDS,
    FixedGroupCount,
    GroupMergeSchedule,
    PowerLawGroupMerge,
)
from ._result import WorkerResult
from ._shared_solve_timeline import SharedSolveTimeline
from ._snapshot_exchanger import SnapshotExchanger
from ._solution import ParallelMaxDivSolution, WorkerSummary
from ._solver import ParallelMaxDivSolver, default_group_count, default_worker_count, warn_about_worker_count
from ._worker_config import WorkerConfig
from ._worker_group_change import WorkerGroupChange
from ._worker_group_tracker import WorkerGroupTracker
from ._worker_grouping import ExchangePartition, WorkerGrouping
from ._worker_groups import WorkerGroupCoordinator, WorkerGroupState
from ._worker_snapshot import WorkerSnapshot

__all__ = [
    "DEFAULT_GROUP_MERGE_RATE",
    "GROUP_MERGE_RATE_BOUNDS",
    "MIN_ITERATIONS_BETWEEN_EXCHANGES",
    "ExchangeIntervalRule",
    "ExchangePartition",
    "FixedExchangeIntervalRule",
    "FixedGroupCount",
    "GroupExchangeSlot",
    "GroupMergeSchedule",
    "ParallelMaxDivSolution",
    "ParallelMaxDivSolver",
    "PowerLawGroupMerge",
    "SharedSolveTimeline",
    "SnapshotExchanger",
    "SpeedAdaptiveExchangeIntervalRule",
    "WorkerConfig",
    "WorkerCoordinator",
    "WorkerGroupChange",
    "WorkerGroupCoordinator",
    "WorkerGroupState",
    "WorkerGroupTracker",
    "WorkerGrouping",
    "WorkerResult",
    "WorkerSnapshot",
    "WorkerSummary",
    "default_group_count",
    "default_worker_count",
    "run_workers",
    "solve_in_worker",
    "warn_about_worker_count",
]
