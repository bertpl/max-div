"""A worker coordinator is a parallel worker's only link to the other workers of its exchange partition.

Two channels leave a worker, each carrying one kind of information:

- **the coordinator** carries only search information, sideways between the workers of 1 exchange
  partition (see `ExchangePartition`), through the partition's `SnapshotExchanger`;
- **the progress queue** (see `_progress_channel`) carries only progress, one-way up to the parent.

The optimization step calls its coordinator in 3 places:

- **batch length:** a batch ends no later than the next exchange (`iters_until_exchange`);
- **after each batch:** the step passes its progress to the coordinator, and the coordinator
  exchanges when the iterations of the current exchange interval are done or the worker's own
  budget is spent (`exchange_if_due`);
- **end of the step:** the step ends when the coordinator reports the worker done
  (`is_worker_done`); the worker's own spent budget ends it only after the partition's barrier broke.

At each exchange, the workers of a partition wait at the partition's barrier until every one of
them has handed in its snapshot.

A worker does not stop when its own budget is spent: it stops at the first exchange at which some
worker of the partition has spent its budget, and that exchange ends the solve for every worker of
the partition. Every worker therefore takes part in every exchange of its partition, the last one
included, and no worker waits at the barrier for one that has already stopped.
"""

import multiprocessing
import sys
import time
from threading import BrokenBarrierError

from max_div._core.solver._duration import Elapsed
from max_div._core.solver._solver_state import SolverState

from ._exchange_interval_rule import ExchangeIntervalRule
from ._snapshot_exchanger import SnapshotExchanger
from ._worker_group_change import WorkerGroupChange
from ._worker_group_tracker import WorkerGroupTracker
from ._worker_grouping import WorkerGrouping
from ._worker_snapshot import WorkerSnapshot


class WorkerCoordinator:
    """A worker coordinator exchanges its worker's snapshots and tracks which group each worker of the partition is in.

    The parent process builds 1 coordinator per worker before the workers spawn; each worker
    receives its own copy. After a worker of the partition is lost, the parent breaks the
    partition's barrier: the coordinator then stops exchanging, and its worker ends when its own
    budget is spent.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        worker_index: int,
        snapshot_exchanger: SnapshotExchanger,
        worker_group_tracker: WorkerGroupTracker,
        exchange_interval_rule: ExchangeIntervalRule,
    ) -> None:
        """Bind the coordinator to its worker and to its partition's exchanger.

        `worker_group_tracker` must be this worker's own, because the coordinator applies every exchange to it.
        """
        self._worker_index = worker_index
        self._snapshot_exchanger = snapshot_exchanger
        self._worker_group_tracker = worker_group_tracker
        self._exchange_interval_rule = exchange_interval_rule
        # the iterations of an exchange interval are counted within the optimization step, from 0 at its start
        self._next_exchange_iter_count = exchange_interval_rule.first_interval()
        # the worker's speed over an interval is measured from the start of the first batch, or from the end
        # of the last exchange
        self._t_interval_start: float | None = None
        self._iter_count_at_interval_start = 0
        self._is_own_budget_spent = False
        self._has_stopped_exchanging = False

    # --------------------------------------------------------------------------
    #  Properties
    # --------------------------------------------------------------------------
    @property
    def worker_index(self) -> int:
        """Return the index of this coordinator's worker."""
        return self._worker_index

    @property
    def group_index(self) -> int:
        """Return the worker's current group; it changes at the exchanges that regroup the workers."""
        return self._worker_group_tracker.group_of(self._worker_index)

    @property
    def snapshot_exchanger(self) -> SnapshotExchanger:
        """Return the exchanger of the worker's exchange partition."""
        return self._snapshot_exchanger

    @property
    def worker_group_changes(self) -> list[WorkerGroupChange]:
        """Return the group dissolutions within the worker's exchange partition so far, in the order they were made."""
        return self._worker_group_tracker.worker_group_changes

    @property
    def is_worker_done(self) -> bool:
        """Return whether the worker's optimization ends.

        It ends at the first exchange at which some worker of the partition has spent its budget.
        After the coordinator stops exchanging, it ends when the worker's own budget is spent.
        """
        if self._has_stopped_exchanging:
            return self._is_own_budget_spent
        else:
            return self._worker_group_tracker.is_solve_over

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def iters_until_exchange(self, iter_count: int) -> int:
        """Return the number of iterations left until the next exchange.

        After the coordinator stops exchanging, no exchange limits a batch, and the result is
        `sys.maxsize`. The first call also starts the clock that measures the worker's speed over
        the first interval.

        Args:
            iter_count: the iterations done so far within the optimization step.
        """
        if self._t_interval_start is None:
            self._t_interval_start = time.monotonic()
        if self._has_stopped_exchanging:
            return sys.maxsize
        else:
            return self._next_exchange_iter_count - iter_count

    def exchange_if_due(self, state: SolverState, progress_fraction: float, iter_count: int, elapsed: Elapsed) -> None:
        """Exchange when the iterations of the current exchange interval are done or the worker's own budget is spent.

        An exchange blocks until every worker of the partition has reached it.

        Args:
            state: the worker's solver state, which adopts its group's best selection when that
                selection is strictly better than its own.
            progress_fraction: the worker's progress through its optimization step after the batch,
                0 to 1; 1 means that its own budget is spent.
            iter_count: the worker's iterations within the optimization step after the batch.
            elapsed: the worker's `Elapsed` (time and iterations) since its solve started, recorded on
                each group change.
        """
        self._is_own_budget_spent = progress_fraction >= 1.0
        is_interval_done = iter_count >= self._next_exchange_iter_count
        if (not self._has_stopped_exchanging) and (self._is_own_budget_spent or is_interval_done):
            self._exchange(state, progress_fraction, iter_count, elapsed)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _exchange(self, state: SolverState, progress_fraction: float, iter_count: int, elapsed: Elapsed) -> None:
        """Swap snapshots with the partition, apply the exchange to the tracker, and adopt the group's best."""
        # --- hand in the snapshot ---------------
        snapshot = WorkerSnapshot(
            score=state.score.as_tuple(),
            selection=state.selected_index_array,
            progress_fraction=progress_fraction,
            iters_per_second=self._iters_per_second_since_interval_start(iter_count),
        )
        try:
            snapshot_per_worker = self._snapshot_exchanger.exchange(self._worker_index, snapshot)
        except BrokenBarrierError:
            # a worker of the partition was lost: this worker finishes its own budget alone
            self._has_stopped_exchanging = True
            return

        # --- apply the exchange -----------------
        self._worker_group_tracker.apply_exchange(snapshot_per_worker, elapsed)
        if not self._worker_group_tracker.is_solve_over:
            # use the score as read back from shared memory, so that it compares exactly with the groups' best scores
            own_score = snapshot_per_worker[self._worker_index].score
            selection = self._worker_group_tracker.selection_to_adopt(self._worker_index, own_score)
            if selection is not None:
                state.adopt_selection(selection)
            self._next_exchange_iter_count = iter_count + self._exchange_interval_rule.next_interval(
                snapshot_per_worker
            )
        self._t_interval_start = time.monotonic()
        self._iter_count_at_interval_start = iter_count

    def _iters_per_second_since_interval_start(self, iter_count: int) -> float:
        """Return the worker's speed since the interval started, without the wait at the previous barrier."""
        if self._t_interval_start is None:
            return 0.0
        t_interval_sec = time.monotonic() - self._t_interval_start
        if t_interval_sec <= 0.0:
            return 0.0
        else:
            return (iter_count - self._iter_count_at_interval_start) / t_interval_sec

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def for_each_worker(
        cls,
        worker_grouping: WorkerGrouping,
        exchange_interval_rule: ExchangeIntervalRule,
        k: int,
        score_length: int,
    ) -> list["WorkerCoordinator"]:
        """Return 1 coordinator per worker, in worker order, over 1 snapshot exchanger per exchange partition.

        Call in the parent process, before the workers spawn. Each worker gets its own tracker of its
        partition's groups, so the trackers stay in the workers' own memory.

        Args:
            worker_grouping: the workers' groups and exchange partitions.
            exchange_interval_rule: the rule that gives every worker the iterations between its exchanges.
            k: the number of items in a selection.
            score_length: the number of components in the workers' score tuples.
        """
        context = multiprocessing.get_context("spawn")
        coordinator_per_worker: dict[int, WorkerCoordinator] = {}
        for exchange_partition in worker_grouping.partitions:
            worker_indices = list(exchange_partition.initial_group_per_worker)
            snapshot_exchanger = SnapshotExchanger(context, worker_indices, k=k, score_length=score_length)
            for worker_index in worker_indices:
                coordinator_per_worker[worker_index] = cls(
                    worker_index,
                    snapshot_exchanger,
                    WorkerGroupTracker(exchange_partition),
                    exchange_interval_rule,
                )
        return [coordinator_per_worker[worker_index] for worker_index in sorted(coordinator_per_worker)]
