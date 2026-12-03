"""The parent maps every worker's events onto one time axis: the shared timeline of a parallel solve.

Each worker counts elapsed time from its own start, and the workers start at slightly different
moments. Each worker reports its start as a `time.monotonic()` reading, one systemwide clock on the
platforms max-div runs on, so the parent can place every worker's events on one axis whose zero is
the earliest worker start. The per-worker offsets are kept: a worker that started first genuinely
searched alone until the others started.

`SharedSolveTimeline.from_worker_results` shifts every worker's events onto that axis once, so the
consumers downstream read three things off it without shifting again: the worker start offsets, the
ordered group history, and the best-known checkpoint trace.
"""

from dataclasses import dataclass

from max_div._core.solver._duration import Elapsed
from max_div._core.solver._score_checkpoint import ScoreCheckpoint

from ._result import WorkerResult
from ._worker_group_change import WorkerGroupChange


@dataclass(frozen=True)
class SharedSolveTimeline:
    """A shared solve timeline holds every worker's events on one time axis whose zero is the earliest worker start.

    - `checkpoints`: all workers' checkpoints, their `elapsed` fields shifted onto the shared axis, in no
      significant order; `best_known_checkpoints` derives the best-known trace from them.
    - `group_changes`: the dissolutions, shifted onto the shared axis and in the order they happened,
      so the field is the group history itself.
    - `start_offsets`: maps a worker index to its start on the axis, zero for the earliest worker.
    """

    start_offsets: dict[int, float]
    checkpoints: list[ScoreCheckpoint]
    group_changes: list[WorkerGroupChange]

    @classmethod
    def from_worker_results(cls, results: list[WorkerResult]) -> "SharedSolveTimeline":
        """Shift every worker's checkpoints, and the group changes, onto the shared axis.

        Only a dynamic grouping changes its groups, and a dynamic grouping has 1 exchange partition
        that holds every worker. Every worker therefore records each group change at the same
        exchange, and the workers' change lists differ only in the clock that stamped them. The
        timeline keeps the list of the lowest-indexed worker that returned a result.

        Args:
            results: what each worker reported, in any order; every result's `t_start` places its
                events. Non-empty.
        """
        t_first_start = WorkerResult.earliest_start_time(results)
        start_offsets = {result.worker_index: result.t_start - t_first_start for result in results}
        # a worker's iteration counts stay its own, so only the time moves onto the shared axis
        start_offsets_elapsed = {
            worker_index: Elapsed(t_elapsed_sec=offset_sec, n_iterations=0)
            for worker_index, offset_sec in start_offsets.items()
        }
        checkpoints = [
            checkpoint.shifted_by(start_offsets_elapsed[result.worker_index])
            for result in results
            for checkpoint in result.solution.score_checkpoints
        ]
        lowest_index_result = min(results, key=lambda result: result.worker_index)
        group_changes = [
            change.shifted_by(start_offsets_elapsed[lowest_index_result.worker_index])
            for change in lowest_index_result.worker_group_changes
        ]
        return cls(start_offsets=start_offsets, checkpoints=checkpoints, group_changes=group_changes)

    def best_known_checkpoints(self) -> list[ScoreCheckpoint]:
        """Return the checkpoints that trace the best score any worker held at each moment, in time order.

        The trace keeps every checkpoint that improves on the best score so far, and ends with the last
        checkpoint that holds the final best score, so its last entry spans the whole solve and the
        solution's `duration` reads the full span. A checkpoint's iteration count stays the holding
        worker's own. Requires at least one checkpoint.
        """
        ordered = sorted(self.checkpoints, key=lambda c: (c.elapsed.t_elapsed_sec, c.worker_index))
        trace: list[ScoreCheckpoint] = []
        for checkpoint in ordered:
            if (not trace) or (trace[-1].score < checkpoint.score):
                trace.append(checkpoint)
        # close the trace at the end of the solve: the latest checkpoint that still holds the best
        # score (max returns the first of equal times, which is the lowest worker index in `ordered`)
        best_score = trace[-1].score
        closing = max(
            (checkpoint for checkpoint in ordered if checkpoint.score == best_score),
            key=lambda checkpoint: checkpoint.elapsed.t_elapsed_sec,
        )
        if closing is not trace[-1]:
            trace.append(closing)
        return trace
