import numpy as np
import pytest

from max_div._core.solver._duration import iterations, seconds
from max_div._core.solver._parallel import (
    MIN_ITERATIONS_BETWEEN_EXCHANGES,
    ExchangeIntervalRule,
    FixedExchangeIntervalRule,
    SpeedAdaptiveExchangeIntervalRule,
    WorkerSnapshot,
)


def _snapshots(*iters_per_second: float) -> dict[int, WorkerSnapshot]:
    """Return 1 snapshot per given speed, by worker index; only the speeds matter to the rules."""
    return {
        worker: WorkerSnapshot(
            score=(1.0,), selection=np.array([0], dtype=np.int32), progress_fraction=0.5, iters_per_second=speed
        )
        for worker, speed in enumerate(iters_per_second)
    }


def test_the_rule_for_a_budget_follows_the_budget_type():
    """An iteration budget gets the fixed rule, a time budget the speed-adaptive one."""
    # --- act / assert -----------------
    assert isinstance(ExchangeIntervalRule.for_budget(iterations(30_000)), FixedExchangeIntervalRule)
    assert isinstance(ExchangeIntervalRule.for_budget(seconds(10)), SpeedAdaptiveExchangeIntervalRule)


@pytest.mark.parametrize(
    "n_iterations, expected_interval",
    [
        (1_500_000, 1_000),
        (16_000, 10),  # 16_000 // 1_500 = 10
        (20_000, 13),  # 20_000 // 1_500 = 13.3, rounded down
        (100, MIN_ITERATIONS_BETWEEN_EXCHANGES),
        (1, MIN_ITERATIONS_BETWEEN_EXCHANGES),
    ],
)
def test_the_fixed_interval_is_the_budget_over_1500_at_least_the_lower_bound(n_iterations: int, expected_interval: int):
    """The fixed rule spreads EXCHANGES_PER_ITERATION_BUDGET exchanges over the budget, with a minimum interval.

    The minimum is MIN_ITERATIONS_BETWEEN_EXCHANGES.
    """
    # --- arrange ----------------------
    rule = ExchangeIntervalRule.for_budget(iterations(n_iterations))

    # --- act / assert -----------------
    assert rule.first_interval() == expected_interval
    assert rule.next_interval(_snapshots(1.0, 1e6)) == expected_interval


@pytest.mark.parametrize(
    "iters_per_second, expected_interval",
    [
        ((8_000.0, 2_000.0, 5_000.0), 100),  # the slowest worker: 0.05 s * 2,000 iterations/s
        ((10_000.0, 10_000.0), 500),
        ((150.0, 10_000.0), MIN_ITERATIONS_BETWEEN_EXCHANGES),  # 0.05 s * 150 = 7.5
        ((0.0, 3_000.0), MIN_ITERATIONS_BETWEEN_EXCHANGES),  # a worker that ran no iteration
    ],
)
def test_the_adaptive_interval_is_the_slowest_worker_s_iterations_in_0_05_s(
    iters_per_second: tuple[float, ...], expected_interval: int
):
    """The adaptive rule fits the slowest worker's iterations into SECONDS_BETWEEN_EXCHANGES, with a minimum interval.

    The minimum is MIN_ITERATIONS_BETWEEN_EXCHANGES.
    """
    # --- arrange ----------------------
    rule = ExchangeIntervalRule.for_budget(seconds(10))

    # --- act / assert -----------------
    assert rule.next_interval(_snapshots(*iters_per_second)) == expected_interval


def test_the_first_adaptive_interval_is_the_lower_bound():
    """No speed is known before the first exchange, so the adaptive rule starts at MIN_ITERATIONS_BETWEEN_EXCHANGES."""
    # --- act / assert -----------------
    assert ExchangeIntervalRule.for_budget(seconds(10)).first_interval() == MIN_ITERATIONS_BETWEEN_EXCHANGES
