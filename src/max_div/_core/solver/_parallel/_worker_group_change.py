"""A worker group change records one dissolution of a worker group during a dynamic parallel solve."""

from dataclasses import dataclass, replace

from max_div._core.solver._duration import Elapsed


@dataclass(frozen=True)
class WorkerGroupChange:
    """A worker group change is one dissolution: the worst-scoring group dissolved and its workers reassigned.

    Every worker of the solve makes each change at the same exchange; a parallel solution lists the
    changes in the order they happened, and `elapsed` counts from the earliest worker start, like
    the solution's checkpoints, so a change can be placed next to them.

    Args:
        elapsed: when the exchange that made the change happened, by the clock and iteration count
            of the lowest-indexed worker that returned a result; under an iteration budget, every
            worker had that iteration count at the exchange.
        progress_fraction: the exchange's furthest progress, the largest progress fraction through
            the optimization step among the workers that took part in it, 0 to 1.
        dissolved_group: index of the dissolved group, as `initial_worker_groups` numbers the groups.
        n_alive_groups_after: how many groups still had workers after the change.
        group_best_scores: each group's best score when the change was made, the dissolved group's
            included.
        reassignments: target group per worker of the dissolved group.
    """

    elapsed: Elapsed
    progress_fraction: float
    dissolved_group: int
    n_alive_groups_after: int
    group_best_scores: dict[int, tuple[float, ...]]
    reassignments: dict[int, int]

    def shifted_by(self, offset: Elapsed) -> "WorkerGroupChange":
        """Return this change with `offset` added to its elapsed time and iterations."""
        return replace(self, elapsed=offset + self.elapsed)
