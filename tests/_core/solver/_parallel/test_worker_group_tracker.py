import numpy as np
import pytest

from max_div._core.solver._parallel import (
    ExchangePartition,
    FixedGroupCount,
    PowerLawGroupMerge,
    WorkerGrouping,
    WorkerGroupTracker,
    WorkerSnapshot,
)


def _dynamic_tracker(n_workers: int) -> WorkerGroupTracker:
    """Return the tracker of a dynamic grouping on the linear schedule (rate 1), with evenly spaced merges."""
    (partition,) = WorkerGrouping.dynamic(n_workers, merge_rate=1.0).partitions
    return WorkerGroupTracker(partition)


def _snapshots(progress_fraction: float, diversity_per_worker: dict[int, float]) -> dict[int, WorkerSnapshot]:
    """Return 1 snapshot per worker at the given progress, with a score that differs only in its diversity.

    Each worker's selection is `[worker]`, so a test can tell whose selection a group holds.
    """
    return {
        worker: WorkerSnapshot(
            score=(3.0, 1.0, diversity),
            selection=np.array([worker], dtype=np.int32),
            progress_fraction=progress_fraction,
            iters_per_second=1_000.0,
        )
        for worker, diversity in diversity_per_worker.items()
    }


def _adopted(tracker: WorkerGroupTracker, worker: int, own_diversity: float) -> list[int] | None:
    """Return the selection that the worker would adopt, as a list, or None."""
    selection = tracker.selection_to_adopt(worker, (3.0, 1.0, own_diversity))
    return None if selection is None else selection.tolist()


# ==================================================================================================
#  Group bests and adoption
# ==================================================================================================
def test_each_group_keeps_its_best_selection_and_members_adopt_it():
    """A worker adopts its group's best only when that beats its own score strictly."""
    # --- arrange ----------------------
    partition = ExchangePartition(initial_group_per_worker={0: 0, 1: 0, 2: 1}, merge_schedule=FixedGroupCount(2))
    tracker = WorkerGroupTracker(partition)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.1, {0: 0.2, 1: 0.5, 2: 0.1}))

    # --- assert -----------------------
    assert _adopted(tracker, 0, own_diversity=0.2) == [1]
    assert _adopted(tracker, 1, own_diversity=0.5) is None  # its own selection is the group's best
    assert _adopted(tracker, 2, own_diversity=0.1) is None  # alone in its group


def test_a_group_best_changes_only_on_a_strictly_better_snapshot():
    """An equal score does not replace the group's best, at a later exchange nor between members."""
    # --- arrange ----------------------
    partition = ExchangePartition(initial_group_per_worker={0: 0, 1: 0}, merge_schedule=FixedGroupCount(1))
    tracker = WorkerGroupTracker(partition)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.1, {0: 0.5, 1: 0.5}))  # a tie between members goes to worker 0
    tracker.record_exchange(_snapshots(0.2, {0: 0.3, 1: 0.5}))  # worker 1 equals the best, so the best stays

    # --- assert -----------------------
    assert _adopted(tracker, 0, own_diversity=0.3) == [0]


def test_a_better_snapshot_replaces_the_group_best():
    """A member that beats the group's best strictly becomes the group's best."""
    # --- arrange ----------------------
    partition = ExchangePartition(initial_group_per_worker={0: 0, 1: 0}, merge_schedule=FixedGroupCount(1))
    tracker = WorkerGroupTracker(partition)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.1, {0: 0.5, 1: 0.2}))
    tracker.record_exchange(_snapshots(0.2, {0: 0.5, 1: 0.7}))

    # --- assert -----------------------
    assert _adopted(tracker, 0, own_diversity=0.5) == [1]


# ==================================================================================================
#  Dissolutions
# ==================================================================================================
def test_no_group_dissolves_while_the_schedule_holds_the_count():
    """At the start of the linear schedule, 4 workers keep 4 groups."""
    # --- arrange ----------------------
    tracker = _dynamic_tracker(4)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.1, {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}))

    # --- assert -----------------------
    assert [tracker.group_of(worker) for worker in range(4)] == [0, 1, 2, 3]


def test_the_worst_group_dissolves_into_the_best_of_the_smallest_groups():
    """Past the first merge, the group with the worst best dissolves, and its worker joins the best-scoring group."""
    # --- arrange ----------------------
    tracker = _dynamic_tracker(4)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.3, {0: 0.4, 1: 0.1, 2: 0.3, 3: 0.2}))  # 4 × 0.7 = 2.8 → 3 groups

    # --- assert -----------------------
    assert [tracker.group_of(worker) for worker in range(4)] == [0, 0, 2, 3]
    assert _adopted(tracker, 1, own_diversity=0.1) == [0]


def test_freed_workers_spread_over_the_smallest_groups():
    """Each freed worker joins the best-scoring group among the smallest, so 2 freed workers go to 2 groups."""
    # --- arrange ----------------------
    partition = ExchangePartition(
        initial_group_per_worker={0: 0, 1: 0, 2: 1, 3: 2},
        merge_schedule=FixedGroupCount(2),
    )
    tracker = WorkerGroupTracker(partition)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.5, {0: 0.1, 1: 0.1, 2: 0.3, 3: 0.2}))

    # --- assert -----------------------
    assert [tracker.group_of(worker) for worker in range(4)] == [1, 2, 1, 2]


def test_several_groups_dissolve_in_1_exchange_when_the_schedule_drops_by_several():
    """An exchange late in the solve dissolves as many groups as the schedule asks for, worst first."""
    # --- arrange ----------------------
    tracker = _dynamic_tracker(4)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.8, {0: 0.1, 1: 0.4, 2: 0.2, 3: 0.3}))  # 4 × 0.2 = 0.8 → 1 group

    # --- assert -----------------------
    assert [tracker.group_of(worker) for worker in range(4)] == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "diversity_per_worker, expected_groups",
    [
        ({0: 0.2, 1: 0.2, 2: 0.5}, [2, 1, 2]),  # tied worst groups: the lowest group index dissolves
        ({0: 0.5, 1: 0.5, 2: 0.1}, [0, 1, 0]),  # tied best targets of equal size: the lowest group index
    ],
)
def test_ties_between_groups_go_to_the_lowest_group_index(
    diversity_per_worker: dict[int, float], expected_groups: list[int]
):
    """Groups with equal best scores are ranked by their index, so every tracker makes the same choice."""
    # --- arrange ----------------------
    partition = ExchangePartition(
        initial_group_per_worker={0: 0, 1: 1, 2: 2},
        merge_schedule=PowerLawGroupMerge(3, rate=1.0),
    )
    tracker = WorkerGroupTracker(partition)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.4, diversity_per_worker))  # 3 × 0.6 = 1.8 → 2 groups

    # --- assert -----------------------
    assert [tracker.group_of(worker) for worker in range(3)] == expected_groups


# ==================================================================================================
#  End of the solve
# ==================================================================================================
def test_an_exchange_at_full_progress_ends_the_solve_and_changes_nothing():
    """When any worker's budget is spent, the exchange ends the solve, without new bests or dissolutions."""
    # --- arrange ----------------------
    tracker = _dynamic_tracker(2)
    tracker.record_exchange(_snapshots(0.1, {0: 0.1, 1: 0.2}))

    # --- act --------------------------
    snapshot_per_worker = _snapshots(0.9, {0: 0.9, 1: 0.2})
    snapshot_per_worker[1] = WorkerSnapshot(
        score=(3.0, 1.0, 0.2), selection=np.array([1], dtype=np.int32), progress_fraction=1.0, iters_per_second=1.0
    )
    tracker.record_exchange(snapshot_per_worker)

    # --- assert -----------------------
    assert tracker.is_solve_over
    assert [tracker.group_of(worker) for worker in range(2)] == [0, 1]
    assert _adopted(tracker, 0, own_diversity=0.1) is None  # worker 0's 0.9 never became its group's best


def test_the_solve_is_not_over_before_an_exchange_at_full_progress():
    """A tracker reports the solve over only after an exchange at full progress."""
    # --- arrange ----------------------
    tracker = _dynamic_tracker(2)

    # --- act --------------------------
    tracker.record_exchange(_snapshots(0.99, {0: 0.1, 1: 0.2}))

    # --- assert -----------------------
    assert not tracker.is_solve_over
