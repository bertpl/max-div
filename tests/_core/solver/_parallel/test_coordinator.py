import copy
import sys
import threading

import numpy as np

from max_div._core.metrics import DistanceMetric, DiversityMetric
from max_div._core.problem import MaxDivProblem
from max_div._core.solver._builders import MaxDivSolverBuilder
from max_div._core.solver._duration import Elapsed, TargetDuration, iterations, seconds
from max_div._core.solver._parallel import (
    ExchangeIntervalRule,
    WorkerCoordinator,
    WorkerGrouping,
)
from max_div._core.solver._presets import SolverPreset
from max_div._core.solver._progress_reporting import Verbosity
from max_div._core.solver._solver_state import SolverState
from tests._core.solver.objectives import full_matrix_reader, simple_objective

_ITERATION_BUDGET = iterations(100)
_ELAPSED = Elapsed(t_elapsed_sec=1.0, n_iterations=20)


def _state_with(indices: list[int]) -> SolverState:
    """Build a solver state over a fixed line of points, holding the given selection."""
    vectors = np.array([[0.0], [1.0], [2.0], [10.0], [20.0], [30.0]], dtype=np.float32)
    state = SolverState.new(
        n=vectors.shape[0],
        data_matrix_reader=full_matrix_reader(vectors, DistanceMetric.l1_manhattan()),
        k=3,
        diversity_objectives=[simple_objective(DiversityMetric.min_separation())],
        constraints=[],
    )
    state.add_many(np.array(indices, dtype=np.int32))
    return state


def _coordinators(
    group_sizes: list[int], budget: TargetDuration = _ITERATION_BUDGET, score_length: int = 3
) -> list[WorkerCoordinator]:
    """Return 1 coordinator per worker of a fixed grouping, as the parallel solver builds them.

    The default score length is that of `_state_with`'s states.
    """
    return WorkerCoordinator.for_each_worker(
        WorkerGrouping.fixed(group_sizes), ExchangeIntervalRule.for_budget(budget), k=5, score_length=score_length
    )


def _builder() -> MaxDivSolverBuilder:
    """Return a builder over a small problem."""
    rng = np.random.default_rng(4)
    problem = MaxDivProblem.new(rng.random((50, 3)).astype(np.float32), k=5)
    return MaxDivSolverBuilder(problem).with_preset(iterations(60), SolverPreset.SMART).with_seed(7)


def _own_copy(coordinator: WorkerCoordinator) -> WorkerCoordinator:
    """Return a copy with its own copy of the exchanger, as each worker process holds after spawning.

    The copy shares the exchanger's shared memory and barrier, and tracks its own buffer.
    """
    own = copy.copy(coordinator)
    own._snapshot_exchanger = copy.copy(coordinator.snapshot_exchanger)
    return own


def _solve_with(coordinator: WorkerCoordinator | None):
    """Solve the small problem, passing the given coordinator down to the solver steps."""
    return _builder().build().solve(verbosity=Verbosity.SILENT, coordinator=coordinator)


# ==================================================================================================
#  Exchanges
# ==================================================================================================
def test_the_first_exchange_comes_after_the_rule_s_first_interval():
    """The interval's iterations are counted within the optimization step, from 0."""
    # --- arrange ----------------------
    (coordinator,) = _coordinators([1])

    # --- act / assert -----------------
    assert coordinator.iters_until_exchange(0) == 10
    assert coordinator.iters_until_exchange(4) == 6


def test_a_worker_exchanges_only_when_the_interval_is_done_or_its_budget_spent():
    """Before the interval ends nothing happens; at its end the next interval starts; a spent budget ends the solve."""
    # --- arrange ----------------------
    (coordinator,) = _coordinators([1])
    state = _state_with([0, 3, 5])
    coordinator.iters_until_exchange(0)

    # --- act / assert -----------------
    coordinator.exchange_if_due(state, 0.05, 5, _ELAPSED)
    assert coordinator.iters_until_exchange(5) == 5  # no exchange yet
    coordinator.exchange_if_due(state, 0.1, 10, _ELAPSED)
    assert coordinator.iters_until_exchange(10) == 10  # exchanged: the next interval starts
    assert not coordinator.is_worker_done
    coordinator.exchange_if_due(state, 1.0, 13, _ELAPSED)
    assert coordinator.is_worker_done


def test_a_worker_adopts_its_group_s_better_selection():
    """At an exchange, a worker whose group mate holds a strictly better selection adopts it."""
    # --- arrange ----------------------
    weaker, stronger = _coordinators([2])
    states = {0: _state_with([0, 1, 2]), 1: _state_with([0, 3, 5])}

    def exchange(coordinator: WorkerCoordinator) -> None:
        """Start the interval's clock and run 1 exchange at 10 iterations."""
        coordinator.iters_until_exchange(0)
        coordinator.exchange_if_due(states[coordinator.worker_index], 0.1, 10, _ELAPSED)

    threads = [threading.Thread(target=exchange, args=(_own_copy(c),)) for c in (weaker, stronger)]

    # --- act --------------------------
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    # --- assert -----------------------
    assert sorted(states[0].selected_index_array.tolist()) == [0, 3, 5]
    assert sorted(states[1].selected_index_array.tolist()) == [0, 3, 5]


def test_a_broken_barrier_lets_the_worker_finish_its_budget_alone():
    """After its partition's barrier breaks, a worker stops exchanging and ends when its own budget is spent."""
    # --- arrange ----------------------
    coordinator, _ = _coordinators([2])
    state = _state_with([0, 3, 5])
    coordinator.snapshot_exchanger.break_barrier()

    # --- act / assert -----------------
    coordinator.exchange_if_due(state, 0.1, 10, _ELAPSED)
    assert coordinator.iters_until_exchange(10) == sys.maxsize
    assert not coordinator.is_worker_done
    coordinator.exchange_if_due(state, 1.0, 100, _ELAPSED)
    assert coordinator.is_worker_done


def test_the_speed_counts_the_iterations_since_the_interval_started(fake_clock):
    """Under a time budget the next interval follows the speed since the last exchange; no elapsed time gives 0."""
    # --- arrange ----------------------
    (coordinator,) = _coordinators([1], seconds(10.0))
    state = _state_with([0, 3, 5])
    coordinator.iters_until_exchange(0)  # the first batch starts the interval's clock

    # --- act / assert -----------------
    fake_clock.advance(0.01)
    coordinator.exchange_if_due(state, 0.1, 10, _ELAPSED)  # 10 iterations in 0.01 s: 1,000 per second
    assert coordinator.iters_until_exchange(10) == 50  # 0.05 s at 1,000 iterations per second
    coordinator.exchange_if_due(state, 0.2, 60, _ELAPSED)  # the clock did not move: no speed is measured
    assert coordinator.iters_until_exchange(60) == 10


def test_the_coordinator_reports_its_worker_and_group():
    """A coordinator names its worker and the worker's group in its tracker."""
    # --- arrange / act ----------------
    coordinators = _coordinators([2, 1])

    # --- assert -----------------------
    assert [(c.worker_index, c.group_index) for c in coordinators] == [(0, 0), (1, 0), (2, 1)]
    assert all(c.worker_group_changes == [] for c in coordinators)


# ==================================================================================================
#  Solving with a coordinator
# ==================================================================================================
def test_a_worker_alone_in_its_partition_searches_as_a_single_solve():
    """A worker that exchanges only with itself reaches exactly the selection that solving alone gives."""
    # --- arrange ----------------------
    _, config = _builder().prepare_storage_and_config()
    (coordinator,) = _coordinators([1], iterations(60), score_length=2 + len(config.diversity_objectives))

    # --- act --------------------------
    with_coordinator = _solve_with(coordinator)
    without = _solve_with(None)

    # --- assert -----------------------
    np.testing.assert_array_equal(np.sort(with_coordinator.i_selected), np.sort(without.i_selected))
    assert all(checkpoint.worker_index == 0 for checkpoint in with_coordinator.score_checkpoints)
