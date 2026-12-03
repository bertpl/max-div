"""A snapshot exchanger lets the workers of 1 exchange partition swap their snapshots behind a barrier.

The parent process creates the exchanger before the workers spawn, and every worker of the
partition inherits it at spawn, like the shared data matrices. At an exchange a worker writes its
snapshot into shared memory, waits at the barrier until every worker of the partition has
written, and reads all snapshots back. The exchanger knows nothing about groups.

The exchanger alternates between 2 buffers, so 1 barrier is enough: a worker overwrites a buffer
only 2 exchanges later, after it passed the next barrier, and every worker reaches that barrier
only after it finished reading the buffer.

Everything in shared memory is fixed-size, so it fits raw shared-memory arrays, one row per
worker of the partition in each buffer:

- the score, as a float64 vector;
- the progress fraction and the iterations per second, as 2 float64 values;
- the selection, as an int32 vector of up to k indices, and its length.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._worker_snapshot import WorkerSnapshot

if TYPE_CHECKING:
    from collections.abc import Sequence
    from multiprocessing.context import BaseContext


class SnapshotExchanger:
    """A snapshot exchanger holds the shared memory and the barrier of 1 exchange partition.

    Each worker process holds its own copy of the exchanger, which tracks the buffer of its next
    exchange; the shared memory and the barrier are the same in every copy.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, context: BaseContext, worker_indices: Sequence[int], k: int, score_length: int) -> None:
        """Allocate the shared memory and the barrier; call in the parent, before the workers spawn.

        Args:
            context: the multiprocessing context that the workers spawn from.
            worker_indices: the workers of the partition, in worker order.
            k: the largest selection that a snapshot can hold.
            score_length: the number of components in the workers' score tuples.
        """
        self._worker_indices = list(worker_indices)
        self._k = k
        self._score_length = score_length
        n_rows = 2 * len(self._worker_indices)  # 2 buffers of 1 row per worker
        self._scores = context.Array("d", n_rows * score_length, lock=False)
        self._progress_and_speeds = context.Array("d", n_rows * 2, lock=False)
        self._selections = context.Array("i", n_rows * k, lock=False)
        self._selection_lengths = context.Array("i", n_rows, lock=False)
        self._barrier = context.Barrier(len(self._worker_indices))
        self._i_buffer = 0

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def exchange(self, worker_index: int, snapshot: WorkerSnapshot) -> dict[int, WorkerSnapshot]:
        """Hand in the worker's snapshot, and return the snapshot of every worker of the partition.

        Blocks until every worker of the partition has handed in its snapshot for this exchange.

        Args:
            worker_index: the worker that hands in the snapshot.
            snapshot: the worker's snapshot.

        Returns:
            The snapshot of each worker of the partition, by worker index, in worker order.

        Raises:
            threading.BrokenBarrierError: If the barrier is broken, before or during the wait.
        """
        # --- write ------------------------------
        scores, progress_and_speeds, selections, selection_lengths = self._buffer_views(self._i_buffer)
        own_row = self._worker_indices.index(worker_index)
        scores[own_row] = snapshot.score
        progress_and_speeds[own_row] = (snapshot.progress_fraction, snapshot.iters_per_second)
        selections[own_row, : len(snapshot.selection)] = snapshot.selection
        selection_lengths[own_row] = len(snapshot.selection)

        # --- wait for every worker --------------
        self._barrier.wait()

        # --- read -------------------------------
        self._i_buffer = 1 - self._i_buffer
        return {
            worker: WorkerSnapshot(
                score=tuple(scores[row].tolist()),
                selection=selections[row, : selection_lengths[row]].copy(),
                progress_fraction=float(progress_and_speeds[row, 0]),
                iters_per_second=float(progress_and_speeds[row, 1]),
            )
            for row, worker in enumerate(self._worker_indices)
        }

    def break_barrier(self) -> None:
        """Break the barrier, so that every worker waiting at it, or arriving at it later, gets a `BrokenBarrierError`."""
        self._barrier.abort()

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _buffer_views(self, i_buffer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return numpy views on 1 buffer of the shared arrays: scores, progress and speeds, selections, lengths."""
        n_workers = len(self._worker_indices)
        rows = slice(i_buffer * n_workers, (i_buffer + 1) * n_workers)
        scores = np.frombuffer(self._scores, dtype=np.float64).reshape(-1, self._score_length)
        progress_and_speeds = np.frombuffer(self._progress_and_speeds, dtype=np.float64).reshape(-1, 2)
        selections = np.frombuffer(self._selections, dtype=np.int32).reshape(-1, self._k)
        selection_lengths = np.frombuffer(self._selection_lengths, dtype=np.int32)
        return scores[rows], progress_and_speeds[rows], selections[rows], selection_lengths[rows]
