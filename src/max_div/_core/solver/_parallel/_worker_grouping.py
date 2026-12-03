"""A worker grouping says how a parallel solve's workers form groups, and which workers exchange with each other.

A worker group is a set of workers that share their best selection at every exchange. A worker
only exchanges with the workers that it can ever share a group with; those workers form an
**exchange partition**, and each partition exchanges behind its own barrier, so no worker waits for
a worker that it never exchanges with:

- a **dynamic** grouping starts every worker in its own group and merges the groups over the solve
  (see `PowerLawGroupMerge`), so every worker can end up with every other: 1 partition holds all
  workers;
- a **fixed** grouping keeps its groups for the whole solve, so each group is a partition of its own,
  and a group of 1 worker never waits at its barrier.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ._merge_schedule import FixedGroupCount, GroupMergeSchedule, PowerLawGroupMerge


@dataclass(frozen=True)
class ExchangePartition:
    """An exchange partition is a set of workers that exchange only among themselves, with their groups' merge schedule.

    Args:
        initial_group_per_worker: each worker's group at the start, by worker index, in worker
            order; group indices are those of the whole solve.
        merge_schedule: the number of groups that this partition holds at each progress fraction.
    """

    initial_group_per_worker: Mapping[int, int]
    merge_schedule: GroupMergeSchedule

    @property
    def worker_indices(self) -> list[int]:
        """Return the indices of this partition's workers, in worker order."""
        return list(self.initial_group_per_worker)


@dataclass(frozen=True)
class WorkerGrouping:
    """A worker grouping holds the exchange partitions of a parallel solve, which together hold every worker once."""

    partitions: tuple[ExchangePartition, ...]

    @property
    def initial_assignment(self) -> list[int]:
        """Return each worker's group at the start, in worker order."""
        group_per_worker = {
            worker: group
            for partition in self.partitions
            for worker, group in partition.initial_group_per_worker.items()
        }
        return [group_per_worker[worker] for worker in sorted(group_per_worker)]

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def dynamic(cls, n_workers: int, merge_rate: float) -> "WorkerGrouping":
        """Return a dynamic grouping: 1 partition of all workers, each starting in its own group.

        Args:
            n_workers: the number of workers.
            merge_rate: how soon the groups merge (see `PowerLawGroupMerge`); the builder
                validates its range.
        """
        partition = ExchangePartition(
            initial_group_per_worker={worker: worker for worker in range(n_workers)},
            merge_schedule=PowerLawGroupMerge(n_workers, merge_rate),
        )
        return cls(partitions=(partition,))

    @classmethod
    def fixed(cls, group_sizes: Sequence[int]) -> "WorkerGrouping":
        """Return a fixed grouping: 1 partition per group, whose group stays together for the whole solve.

        Args:
            group_sizes: the size of each group, as consecutive runs over the worker order.

        Raises:
            ValueError: If a group is empty.
        """
        if any(size <= 0 for size in group_sizes):
            raise ValueError(f"Every worker group needs at least one worker; got sizes {list(group_sizes)}.")
        partitions = []
        first_worker = 0
        for group, size in enumerate(group_sizes):
            partitions.append(
                ExchangePartition(
                    initial_group_per_worker={worker: group for worker in range(first_worker, first_worker + size)},
                    merge_schedule=FixedGroupCount(1),
                )
            )
            first_worker += size
        return cls(partitions=tuple(partitions))
