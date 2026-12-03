"""A worker snapshot carries a worker's state to the other workers of its exchange partition at an exchange."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class WorkerSnapshot:
    """A worker snapshot holds a worker's score, selection, progress and speed at an exchange.

    Args:
        score: the worker's score, as `Score.as_tuple()` orders it.
        selection: the selection that `score` belongs to.
        progress_fraction: the worker's progress through its optimization step, 0 to 1.
        iters_per_second: the worker's iterations per second since its previous exchange, without
            its waiting time at the barrier; 0 when it ran no iteration since then.
    """

    score: tuple[float, ...]
    selection: NDArray[np.int32]
    progress_fraction: float
    iters_per_second: float
