"""A worker group tracker holds the groups of 1 exchange partition, and updates and merges them at each exchange.

Every worker of a partition holds its own tracker in its own memory, without shared memory or
locks. At each exchange every tracker receives the same snapshots and makes the same changes, so
the trackers of a partition stay equal to each other, and no worker's timing changes a result.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from max_div._core.solver._duration import Elapsed

from ._worker_group_change import WorkerGroupChange
from ._worker_grouping import ExchangePartition
from ._worker_snapshot import WorkerSnapshot


class WorkerGroupTracker:
    """A worker group tracker holds each worker's group, each group's best selection so far, and the changes made."""

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, exchange_partition: ExchangePartition) -> None:
        """Start from the exchange partition's initial groups, with no best selection yet."""
        self._merge_schedule = exchange_partition.merge_schedule
        self._group_per_worker: dict[int, int] = dict(exchange_partition.initial_group_per_worker)
        self._best_score_per_group: dict[int, tuple[float, ...]] = {}
        self._best_selection_per_group: dict[int, NDArray[np.int32]] = {}
        self._is_solve_over = False
        self._worker_group_changes: list[WorkerGroupChange] = []

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def apply_exchange(self, snapshot_per_worker: Mapping[int, WorkerSnapshot], elapsed: Elapsed) -> None:
        """Apply the rules of 1 exchange to the snapshots of every worker of the partition.

        The exchange's furthest progress, the largest progress fraction among the snapshots, is
        the same in every tracker of the partition, and sets the group count that the merge schedule asks for:

        - at a furthest progress of 1 the solve is over for the partition, and nothing else
          changes, so the last exchange of a solve never regroups a worker;
        - otherwise each worker's snapshot replaces its group's best when the snapshot's score beats
          that best strictly, and among workers of 1 group with equal scores the lowest worker index
          wins; then groups dissolve until their count matches the merge schedule.

        Args:
            snapshot_per_worker: the snapshot of each worker of the partition, by worker index.
            elapsed: the caller's `Elapsed` (time and iterations) since its solve started, recorded on each change.
        """
        furthest_progress_fraction = max(snapshot.progress_fraction for snapshot in snapshot_per_worker.values())
        if furthest_progress_fraction >= 1.0:
            self._is_solve_over = True
        else:
            # --- update each group's best -------
            for worker in sorted(snapshot_per_worker):
                snapshot = snapshot_per_worker[worker]
                group = self._group_per_worker[worker]
                if (group not in self._best_score_per_group) or (snapshot.score > self._best_score_per_group[group]):
                    self._best_score_per_group[group] = snapshot.score
                    self._best_selection_per_group[group] = snapshot.selection

            # --- merge groups as scheduled ------
            target_group_count = self._merge_schedule.group_count(furthest_progress_fraction)
            while len(self._best_score_per_group) > target_group_count:
                self._dissolve_worst_group(furthest_progress_fraction, elapsed)

    @property
    def is_solve_over(self) -> bool:
        """Return whether an exchange found the partition's budget spent."""
        return self._is_solve_over

    @property
    def worker_group_changes(self) -> list[WorkerGroupChange]:
        """Return the dissolutions made so far, in the order they were made."""
        return list(self._worker_group_changes)

    def group_of(self, worker_index: int) -> int:
        """Return the worker's current group."""
        return self._group_per_worker[worker_index]

    def selection_to_adopt(self, worker_index: int, own_score: tuple[float, ...]) -> NDArray[np.int32] | None:
        """Return the best selection of the worker's group when it beats the worker's own score strictly, else None.

        Call only after an exchange that did not end the solve: before the first exchange, no group has a best
        selection yet. The returned array is the tracker's own; copy it before changing it.
        """
        group = self._group_per_worker[worker_index]
        if self._best_score_per_group[group] > own_score:
            return self._best_selection_per_group[group]
        else:
            return None

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _dissolve_worst_group(self, furthest_progress_fraction: float, elapsed: Elapsed) -> None:
        """Dissolve the group whose best score is the lowest, and move each of its workers to a remaining group.

        When several groups share the lowest best score, the one with the lowest group index
        dissolves. Each freed worker, in worker order, joins the best-scoring group among the smallest
        remaining ones; a group's size includes the freed workers that already joined it.

        Dropping the dissolved group's best selection never loses the partition's best score,
        because every remaining group's best is at least as good. The dissolution is recorded as a
        `WorkerGroupChange`.

        Args:
            furthest_progress_fraction: the exchange's furthest progress, recorded on the change.
            elapsed: the caller's `Elapsed` (time and iterations) since its solve started, recorded on the change.
        """
        group_best_scores = dict(self._best_score_per_group)
        worst_group = min(self._best_score_per_group, key=lambda group: (self._best_score_per_group[group], group))
        del self._best_score_per_group[worst_group]
        del self._best_selection_per_group[worst_group]
        size_per_remaining_group = dict.fromkeys(self._best_score_per_group, 0)
        for group in self._group_per_worker.values():
            if group != worst_group:
                size_per_remaining_group[group] += 1
        reassignments: dict[int, int] = {}
        for worker in sorted(self._group_per_worker):
            if self._group_per_worker[worker] == worst_group:
                smallest_size = min(size_per_remaining_group.values())
                target_group = max(
                    (group for group, size in size_per_remaining_group.items() if size == smallest_size),
                    key=lambda group: (self._best_score_per_group[group], -group),
                )
                size_per_remaining_group[target_group] += 1
                self._group_per_worker[worker] = target_group
                reassignments[worker] = target_group
        self._worker_group_changes.append(
            WorkerGroupChange(
                elapsed=elapsed,
                progress_fraction=furthest_progress_fraction,
                dissolved_group=worst_group,
                n_alive_groups_after=len(self._best_score_per_group),
                group_best_scores=group_best_scores,
                reassignments=reassignments,
            )
        )
