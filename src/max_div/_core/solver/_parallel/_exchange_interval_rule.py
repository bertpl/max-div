"""An exchange interval rule gives the number of iterations between 2 exchanges of a parallel solve's workers.

Every worker of an exchange partition evaluates the rule on the same snapshots, so all reach the
same interval and meet at the same iteration count. Under an iteration budget the rule ignores the
snapshots' speeds, which keeps timing out of the results; under a time budget it follows the
slowest worker's speed.

In benchmarks, a solve's quality followed the number of exchanges that it made, under both budget
types, and not the time between them.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from max_div._core.solver._duration import TargetDuration, TargetIterationCount

from ._worker_snapshot import WorkerSnapshot

# The fewest iterations between 2 exchanges under any budget. Smaller intervals did not improve
# quality in any measurement, and the wait at the barrier grows as the interval shrinks.
MIN_ITERATIONS_BETWEEN_EXCHANGES = 10

# The number of exchanges that a solve on an iteration budget makes: twice the smallest number that
# matched the quality of more frequent exchanges in benchmarks.
EXCHANGES_PER_ITERATION_BUDGET = 1_500

# The time between 2 exchanges under a time budget: the cadence of the asynchronous exchanges that
# the synchronized ones replaced, so a solve makes about as many exchanges as before.
SECONDS_BETWEEN_EXCHANGES = 0.05


class ExchangeIntervalRule(ABC):
    """An exchange interval rule gives the iterations until the next exchange, at least `MIN_ITERATIONS_BETWEEN_EXCHANGES`."""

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
        """Return the rule for an optimization step of the given duration: fixed for an iteration budget, else adaptive."""
        if isinstance(duration, TargetIterationCount):
            return FixedExchangeIntervalRule(round(duration.value()))
        else:
            return SpeedAdaptiveExchangeIntervalRule()


class FixedExchangeIntervalRule(ExchangeIntervalRule):
    """A fixed rule spreads `EXCHANGES_PER_ITERATION_BUDGET` exchanges evenly over an iteration budget."""

    def __init__(self, n_iterations: int) -> None:
        """Compute the interval for an optimization step of `n_iterations` iterations."""
        self._interval = max(MIN_ITERATIONS_BETWEEN_EXCHANGES, n_iterations // EXCHANGES_PER_ITERATION_BUDGET)

    def first_interval(self) -> int:
        """Return the fixed interval."""
        return self._interval

    def next_interval(self, snapshot_per_worker: Mapping[int, WorkerSnapshot]) -> int:
        """Return the fixed interval, whatever the snapshots."""
        return self._interval


class SpeedAdaptiveExchangeIntervalRule(ExchangeIntervalRule):
    """A speed-adaptive rule sets each interval to the slowest worker's iterations in `SECONDS_BETWEEN_EXCHANGES`.

    The first interval is the lower bound, because no speed is known before the first exchange.
    """

    def first_interval(self) -> int:
        """Return the lower bound."""
        return MIN_ITERATIONS_BETWEEN_EXCHANGES

    def next_interval(self, snapshot_per_worker: Mapping[int, WorkerSnapshot]) -> int:
        """Return the slowest worker's iterations in `SECONDS_BETWEEN_EXCHANGES`, at least the lower bound."""
        slowest_iters_per_second = min(snapshot.iters_per_second for snapshot in snapshot_per_worker.values())
        return max(MIN_ITERATIONS_BETWEEN_EXCHANGES, int(SECONDS_BETWEEN_EXCHANGES * slowest_iters_per_second))
