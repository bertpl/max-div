import pytest

from max_div._core.solver._parallel import FixedGroupCount, PowerLawGroupMerge, WorkerGrouping


def test_a_dynamic_grouping_has_1_partition_of_all_workers_in_their_own_groups():
    """A dynamic grouping puts every worker in 1 partition, each in its own group, under the power-law schedule."""
    # --- act --------------------------
    grouping = WorkerGrouping.dynamic(n_workers=4, merge_rate=2.0)

    # --- assert -----------------------
    (partition,) = grouping.partitions
    assert list(partition.initial_group_per_worker) == [0, 1, 2, 3]
    assert dict(partition.initial_group_per_worker) == {0: 0, 1: 1, 2: 2, 3: 3}
    assert isinstance(partition.merge_schedule, PowerLawGroupMerge)
    assert partition.merge_schedule.group_count(0.0) == 4
    assert grouping.initial_assignment == [0, 1, 2, 3]


def test_a_fixed_grouping_has_1_partition_per_group():
    """A fixed grouping makes each group a partition of its own, whose schedule keeps that 1 group."""
    # --- act --------------------------
    grouping = WorkerGrouping.fixed([3, 1, 2])

    # --- assert -----------------------
    assert [list(partition.initial_group_per_worker) for partition in grouping.partitions] == [[0, 1, 2], [3], [4, 5]]
    assert [dict(partition.initial_group_per_worker) for partition in grouping.partitions] == [
        {0: 0, 1: 0, 2: 0},
        {3: 1},
        {4: 2, 5: 2},
    ]
    assert all(isinstance(partition.merge_schedule, FixedGroupCount) for partition in grouping.partitions)
    assert all(partition.merge_schedule.group_count(0.5) == 1 for partition in grouping.partitions)
    assert grouping.initial_assignment == [0, 0, 0, 1, 2, 2]


@pytest.mark.parametrize("group_sizes", [[2, 0, 1], [0], [-1, 3]])
def test_a_fixed_grouping_rejects_an_empty_group(group_sizes: list[int]):
    """Every group of a fixed grouping needs at least 1 worker."""
    # --- act / assert -----------------
    with pytest.raises(ValueError, match="at least one worker"):
        WorkerGrouping.fixed(group_sizes)
