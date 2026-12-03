import math
from itertools import pairwise
from unittest.mock import Mock

import numpy as np
import pytest
from numpy._typing import NDArray

from max_div._core._utils import Timer
from max_div._core._warnings import SolverBudgetWarning
from max_div._core.solver._duration import E2eBudget, iterations, seconds
from max_div._core.solver._score_checkpoint import ScoreCheckpoint
from max_div._core.solver._solver_state import SolverState
from max_div._core.solver._solver_step import InitializationStep, OptimizationStep, SolverStepResult
from max_div._core.solver._step_identity import SolverStepIdentity
from max_div._core.solver._strategies import InitializationStrategy, OptimizationStrategy
from tests._core.conftest import FakeClock

# ==================================================================================================
#  Helpers
# ==================================================================================================

# each step records its checkpoints under this identity when run on its own in these tests
_STEP_IDENTITY = SolverStepIdentity(1, "test")


# ==================================================================================================
#  Test strategy implementations
# ==================================================================================================
class InitTest(InitializationStrategy):
    def __init__(self):
        super().__init__()
        self._n_iterations = 0

    def get_next_samples(self, state: SolverState, k_remaining: int | np.int32) -> NDArray[np.int32]:
        self._n_iterations += 1
        return state.not_selected_index_array[:k_remaining]


class OptimTest(OptimizationStrategy):
    def __init__(self):
        super().__init__()
        self._n_iterations = 0
        self._progress_fracs = []

    def _perform_single_iteration(self, state: SolverState, progress_frac: float):
        self._n_iterations += 1
        self._progress_fracs.append(progress_frac)


class OptimTickingTest(OptimTest):
    """Each iteration advances the fake clock, so a time-budgeted run terminates."""

    def __init__(self, clock: FakeClock, dt_sec: float):
        """Store the clock and the seconds each iteration advances it."""
        super().__init__()
        self._clock = clock
        self._dt_sec = dt_sec

    def _perform_single_iteration(self, state: SolverState, progress_frac: float):
        """Run the parent's iteration bookkeeping, then advance the clock by `dt_sec`."""
        super()._perform_single_iteration(state, progress_frac)
        self._clock.advance(self._dt_sec)


class DummySolverState:
    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k
        self.m = 0
        self.n_selected = 0
        self.score = Mock()

    def add(self, s: int):
        self.n_selected += 1

    def add_many(self, samples: NDArray[np.int32], parallel: bool = False):
        self.n_selected += len(samples)

    @property
    def selected_index_array(self):
        """Return the indices currently counted as selected."""
        return np.arange(self.n_selected, dtype=np.int32)

    @property
    def not_selected_index_array(self):
        """Return the indices not currently counted as selected."""
        return np.arange(self.n, dtype=np.int32)[self.n_selected :]


# ==================================================================================================
#  Checks
# ==================================================================================================
def assert_score_checkpoints_are_sane(score_checkpoints: list[ScoreCheckpoint]):
    # --- non-empty ------------------------------
    assert len(score_checkpoints) >= 1, "score_checkpoints must contain at least one entry"

    # --- check iteration counts -----------------
    iter_values = [checkpoint.elapsed.n_iterations for checkpoint in score_checkpoints]
    assert min(iter_values) >= 0, "score_checkpoints contains negative iteration counts"
    assert len(iter_values) == len(set(iter_values)), "score_checkpoints contains duplicate iteration counts"
    assert iter_values == sorted(iter_values), "score_checkpoints iteration counts should be strictly increasing"
    for j in range(len(iter_values) - 1):
        # subsequent iteration counts should be roughly ~10% spaced apart
        i, i_next = iter_values[j], iter_values[j + 1]
        i_delta = i_next - i

        # allowed ranges
        i_delta_min = math.floor(0.09 * i)
        i_delta_max = max(1, math.ceil(0.11 * i))
        if j == len(iter_values) - 2:
            i_delta_min = 0  # last checkpoint is allowed to be closer

        # check in range
        assert i_delta_min <= i_delta <= i_delta_max, f"checkpoints should be ~10%-spaced; here: {i} -> {i_next}"

    # --- check elapsed times --------------------
    t_values = [checkpoint.elapsed.t_elapsed_sec for checkpoint in score_checkpoints]
    assert min(t_values) >= 0.0, "score_checkpoints contains negative elapsed times"
    # NOTE: duplicate time values can happen if iterations are very fast, so we don't assert uniqueness here
    assert t_values == sorted(t_values), "score_checkpoints elapsed times should be non-decreasing"


# ==================================================================================================
#  InitializationStep
# ==================================================================================================
def test_initialization_step_validation():
    # this should work just fine
    _ = InitializationStep(InitTest())

    # this should not work fine
    with pytest.raises(TypeError):
        _ = InitializationStep(OptimTest())


def test_initialization_step_name():
    # --- arrange ----------------------
    strategy = InitTest()
    step = InitializationStep(strategy)

    # --- act --------------------------
    step_name = step.name()

    # --- assert -----------------------
    assert step_name == strategy.name


def test_initialization_step_run():
    # --- arrange ----------------------
    strategy = InitTest()
    step = InitializationStep(strategy)
    state = DummySolverState(n=100, k=10)

    # --- act --------------------------
    result = step.run(state, _STEP_IDENTITY)

    # --- assert -----------------------
    assert strategy._n_iterations == 1, "This initialization should take exactly 1 iteration"
    assert isinstance(result, SolverStepResult)
    assert result.elapsed.n_iterations == 1, "This initialization should take exactly 1 iteration"
    assert_score_checkpoints_are_sane(result.score_checkpoints)


# ==================================================================================================
#  OptimizationStep
# ==================================================================================================
def test_optimization_step_validation():
    # this should work just fine
    _ = OptimizationStep(OptimTest(), duration=seconds(1))

    # this should not work fine
    with pytest.raises(TypeError):
        _ = OptimizationStep(InitTest(), duration=seconds(1))


def test_optimization_step_name():
    # --- arrange ----------------------
    strategy = OptimTest()
    step = OptimizationStep(strategy, duration=seconds(1))

    # --- act --------------------------
    step_name = step.name()

    # --- assert -----------------------
    assert step_name == strategy.name


def test_optimization_step_run_iterations():
    # --- arrange ----------------------
    strategy = OptimTest()
    step = OptimizationStep(strategy, duration=iterations(123))
    state = Mock()

    # --- act --------------------------
    result = step.run(state, _STEP_IDENTITY)

    # --- assert -----------------------
    assert strategy._n_iterations == 123
    for i, progress_frac in enumerate(strategy._progress_fracs):
        assert math.isclose(i / 123, progress_frac)

    assert isinstance(result, SolverStepResult)
    assert result.elapsed.n_iterations == 123
    assert_score_checkpoints_are_sane(result.score_checkpoints)


def test_optimization_step_run_seconds(fake_clock):
    """A time-budgeted step iterates until its budget is spent, and reports at least that much time."""
    # --- arrange ----------------------
    strategy = OptimTickingTest(fake_clock, dt_sec=0.001)
    step = OptimizationStep(strategy, duration=seconds(0.1))
    state = Mock()

    # --- act --------------------------
    with Timer() as t:
        result = step.run(state, _STEP_IDENTITY)

    # --- assert -----------------------
    assert t.t_elapsed_sec() >= 0.1
    assert isinstance(result, SolverStepResult)
    assert result.elapsed.t_elapsed_sec >= 0.1
    assert result.elapsed.n_iterations == strategy._n_iterations > 0
    assert_score_checkpoints_are_sane(result.score_checkpoints)


def test_optimization_step_runs_under_the_budgets_remaining_time(fake_clock):
    """With an end-to-end budget set, the step runs for what remains of it, not its configured duration."""
    # --- arrange ----------------------
    strategy = OptimTickingTest(fake_clock, dt_sec=0.001)
    step = OptimizationStep(strategy, duration=seconds(100.0))
    step.set_e2e_budget(E2eBudget(10.0).started())
    fake_clock.advance(9.9)  # setup ate all but 0.1s of the budget

    # --- act --------------------------
    result = step.run(Mock(), _STEP_IDENTITY)

    # --- assert -----------------------
    assert 0.1 <= result.elapsed.t_elapsed_sec < 1.0  # the remaining 0.1s, nowhere near the 100s duration


def test_optimization_step_skips_when_the_budget_is_spent(fake_clock):
    """A spent end-to-end budget warns and returns a zero-iteration result with the current score."""
    # --- arrange ----------------------
    strategy = OptimTest()
    step = OptimizationStep(strategy, duration=seconds(100.0))
    step.set_e2e_budget(E2eBudget(10.0).started())
    fake_clock.advance(11.0)

    # --- act --------------------------
    with pytest.warns(SolverBudgetWarning, match="spent before optimization started"):
        result = step.run(Mock(), _STEP_IDENTITY)

    # --- assert -----------------------
    assert strategy._n_iterations == 0
    assert result.elapsed.n_iterations == 0


# ==================================================================================================
#  Batch sizing and the coordinator
# ==================================================================================================
class _BatchLimitingCoordinator:
    """A stand-in coordinator exchanges every `interval` iterations and ends the step with the worker's budget."""

    worker_index = 0
    group_index = 0

    def __init__(self, interval: int) -> None:
        """Exchange every `interval` iterations, with no batch recorded yet."""
        self._interval = interval
        self.exchange_if_due_calls: list[tuple[float, int]] = []

    @property
    def is_worker_done(self) -> bool:
        """Return whether the last batch spent the worker's budget."""
        if self.exchange_if_due_calls:
            return self.exchange_if_due_calls[-1][0] >= 1.0
        else:
            return False

    def iters_until_exchange(self, iter_count: int) -> int:
        """Return the iterations to the next multiple of `interval`."""
        return self._interval - iter_count % self._interval

    def exchange_if_due(self, state, progress_fraction: float, iter_count: int, elapsed) -> None:
        """Record the batch's progress fraction and iteration count."""
        self.exchange_if_due_calls.append((progress_fraction, iter_count))


@pytest.mark.parametrize("coordinator, expected_n_iters", [(None, 500), (_BatchLimitingCoordinator(37), 37)])
def test_determine_n_iterations_ends_a_batch_at_the_first_limit(coordinator, expected_n_iters: int):
    """A batch ends at the next progress report, here 0.5 s at 1,000 iterations/s, or earlier at the next exchange."""
    # --- arrange ----------------------
    progress = Mock(est_iters_per_second=1000.0, est_n_iters_remaining=10**9, iter_count=0)

    # --- act / assert -----------------
    assert OptimizationStep._determine_n_iterations(progress, 10**9, coordinator) == expected_n_iters


def test_a_coordinator_sees_every_batch_and_its_exchanges_leave_the_checkpoints_unchanged():
    """Each batch ends at an exchange and reaches the coordinator, and the checkpoints stay those of a single solve."""
    # --- arrange ----------------------
    coordinator = _BatchLimitingCoordinator(7)
    step_single = OptimizationStep(OptimTest(), duration=iterations(500))
    step_worker = OptimizationStep(OptimTest(), duration=iterations(500))

    # --- act --------------------------
    result_single = step_single.run(Mock(), _STEP_IDENTITY)
    result_worker = step_worker.run(Mock(), _STEP_IDENTITY, coordinator=coordinator)

    # --- assert -----------------------
    iter_counts = [0, *(iter_count for _, iter_count in coordinator.exchange_if_due_calls)]
    assert all(start // 7 == (end - 1) // 7 for start, end in pairwise(iter_counts))  # no batch crosses an exchange
    assert coordinator.exchange_if_due_calls[-1] == (1.0, 500)  # the last batch ends with the worker's budget
    checkpoint_counts = [[c.elapsed.n_iterations for c in r.score_checkpoints] for r in (result_single, result_worker)]
    assert checkpoint_counts[0] == checkpoint_counts[1]


def test_a_worker_whose_budget_is_spent_before_optimization_still_goes_to_an_exchange(fake_clock):
    """A skipped step passes a spent budget to its coordinator, so the worker's exchange partition ends together."""
    # --- arrange ----------------------
    coordinator = _BatchLimitingCoordinator(7)
    step = OptimizationStep(OptimTest(), duration=seconds(100.0))
    step.set_e2e_budget(E2eBudget(10.0).started())
    fake_clock.advance(11.0)

    # --- act --------------------------
    with pytest.warns(SolverBudgetWarning, match="spent before optimization started"):
        step.run(Mock(), _STEP_IDENTITY, coordinator=coordinator)

    # --- assert -----------------------
    assert coordinator.exchange_if_due_calls == [(1.0, 0)]


def test_a_step_records_the_selection_only_when_asked():
    """A checkpoint holds the state's selection of that moment when the step is asked to record it, else None."""
    # --- arrange ----------------------
    step = InitializationStep(InitTest())
    state = DummySolverState(n=100, k=10)

    # --- act --------------------------
    recorded = step.run(state, _STEP_IDENTITY, intermediate_selections_enabled=True).score_checkpoints[-1].i_selected
    unrecorded = step.run(DummySolverState(n=100, k=10), _STEP_IDENTITY).score_checkpoints[-1].i_selected

    # --- assert -----------------------
    assert recorded is not None
    assert np.array_equal(recorded, np.arange(10, dtype=np.int32))
    assert unrecorded is None
