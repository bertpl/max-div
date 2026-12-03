"""An exchange interval rule gives the number of iterations between 2 exchanges of a parallel solve's workers.

Every worker of an exchange partition evaluates the rule on the same snapshots, so all reach the
same interval and meet at the same iteration count. The rule depends on the budget type:

- **iteration budget:** the rule ignores the snapshots' speeds, so the results do not depend on how
  fast each worker runs;
- **time budget:** the rule follows the slowest worker's speed.

A solve's quality depends on the number of exchanges that it makes, under both budget types, not on
the time between them.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from max_div._core.solver._duration import TargetDuration, TargetIterationCount

from ._worker_snapshot import WorkerSnapshot

# The fewest iterations between 2 exchanges under any budget. Smaller intervals do not improve
# quality, and the time that workers spend waiting for each other grows as the interval shrinks.
MIN_ITERATIONS_BETWEEN_EXCHANGES = 10

# The number of exchanges that a solve on an iteration budget makes: twice the smallest number that
# reaches the quality of more frequent exchanges.
EXCHANGES_PER_ITERATION_BUDGET = 1_500

# The time between 2 exchanges under a time budget, in seconds.
SECONDS_BETWEEN_EXCHANGES = 0.05


class ExchangeIntervalRule(ABC):
    """An exchange interval rule gives the iterations until the next exchange.

    Every interval is at least `MIN_ITERATIONS_BETWEEN_EXCHANGES`.
    """

    @abstractmethod
    def first_interval(self) -> int:
        """Return the iterations from the start of the optimization step to the first exchange."""

    @abstractmethod
    def next_interval(self, snapshot_per_worker: Mapping[int, WorkerSnapshot]) -> int:
        """Return the iterations from an exchange to the next one, given the snapshots of that exchange."""

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @staticmethod
    def for_budget(duration: TargetDuration) -> "ExchangeIntervalRule":
        """Return the rule for an optimization step of the given duration: fixed for iterations, else adaptive."""
        if isinstance(duration, TargetIterationCount):
            return FixedExchangeIntervalRule(round(duration.value()))
        else:
            return SpeedAdaptiveExchangeIntervalRule()


class FixedExchangeIntervalRule(ExchangeIntervalRule):
    """A fixed rule spreads `EXCHANGES_PER_ITERATION_BUDGET` exchanges evenly over an iteration budget."""

    def __init__(self, n_step_iterations: int) -> None:
        """Compute the interval for an optimization step of `n_step_iterations` iterations."""
        self._interval = max(MIN_ITERATIONS_BETWEEN_EXCHANGES, n_step_iterations // EXCHANGES_PER_ITERATION_BUDGET)

    def first_interval(self) -> int:
        """Return the fixed interval."""
        return self._interval

    def next_interval(self, snapshot_per_worker: Mapping[int, WorkerSnapshot]) -> int:
        """Return the fixed interval, whatever the snapshots."""
        return self._interval


class SpeedAdaptiveExchangeIntervalRule(ExchangeIntervalRule):
    """A speed-adaptive rule sets each interval to the iterations that the slowest worker runs in a fixed time.

    That time is `SECONDS_BETWEEN_EXCHANGES`. The first interval is `MIN_ITERATIONS_BETWEEN_EXCHANGES`,
    because no speed is known before the first exchange.
    """

    def first_interval(self) -> int:
        """Return `MIN_ITERATIONS_BETWEEN_EXCHANGES`."""
        return MIN_ITERATIONS_BETWEEN_EXCHANGES

    def next_interval(self, snapshot_per_worker: Mapping[int, WorkerSnapshot]) -> int:
        """Return the iterations that the slowest worker runs in `SECONDS_BETWEEN_EXCHANGES` seconds.

        The interval is at least `MIN_ITERATIONS_BETWEEN_EXCHANGES`.
        """
        slowest_iters_per_second = min(snapshot.iters_per_second for snapshot in snapshot_per_worker.values())
        return max(MIN_ITERATIONS_BETWEEN_EXCHANGES, int(SECONDS_BETWEEN_EXCHANGES * slowest_iters_per_second))
