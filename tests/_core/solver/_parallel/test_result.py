import numpy as np
import pytest

from max_div._core.solver._duration import Elapsed
from max_div._core.solver._parallel import WorkerResult
from max_div._core.solver._parallel._result import WorkerFailure
from max_div._core.solver._score import Score
from max_div._core.solver._score_checkpoint import ScoreCheckpoint
from max_div._core.solver._solution import MaxDivSolution
from max_div._core.solver._step_identity import SolverStepIdentity


def _result(worker_index: int, diversity: float) -> WorkerResult:
    """Return a result carrying the given diversity, with everything else held equal."""
    score = Score(size=1.0, constraints=1.0, diversities=(diversity,))
    solution = MaxDivSolution(
        i_selected=np.array([worker_index], dtype=np.int32),
        score_checkpoints=[
            ScoreCheckpoint(SolverStepIdentity(1, "step"), Elapsed(t_elapsed_sec=1.0, n_iterations=10), score)
        ],
        step_durations=[],
    )
    return WorkerResult(worker_index=worker_index, seed=worker_index, t_start=0.0, solution=solution)


def test_best_picks_the_highest_score():
    """The winner is the worker that scored best, wherever it sits in the list."""
    # --- arrange / act ----------------
    winner = WorkerResult.best([_result(0, 0.1), _result(1, 0.9), _result(2, 0.5)])

    # --- assert -----------------------
    assert winner.worker_index == 1


def test_best_breaks_ties_by_lowest_worker_index():
    """Equal scores resolve to the lowest index, so the winner never depends on who finished first."""
    # --- arrange ----------------------
    tied = [_result(2, 0.7), _result(0, 0.7), _result(1, 0.7)]

    # --- act --------------------------
    winner = WorkerResult.best(tied)

    # --- assert -----------------------
    assert winner.worker_index == 0
    assert WorkerResult.best(list(reversed(tied))).worker_index == 0  # and not on list order either


def test_best_rejects_an_empty_result_list():
    """No results means every worker failed, which is an error rather than an empty answer."""
    # --- arrange / act / assert -------
    with pytest.raises(ValueError, match="every worker failed"):
        WorkerResult.best([])


@pytest.mark.parametrize(
    "exit_code, expected_error",
    [
        (-9, "process was killed by the OS (exit code -9) and hence didn't return a result"),
        (1, "process stopped unexpectedly (exit code 1) and hence didn't return a result"),
    ],
)
def test_a_failure_from_an_exit_code_says_what_happened_to_the_process(exit_code: int, expected_error: str):
    """A failure counts as killed only for exit code -9, and only then does the raised error name a likely cause."""
    # --- arrange / act ----------------
    failure = WorkerFailure.from_exit_code(worker_index=3, exit_code=exit_code)
    with pytest.raises(ValueError, match="every worker failed") as exc_info:
        WorkerResult.best([], [failure])

    # --- assert -----------------------
    assert failure.error == expected_error
    assert failure.was_killed == (exit_code == -9)
    assert f"Worker 3's failure:\n{expected_error}" in str(exc_info.value)
    assert ("memory ran out" in str(exc_info.value)) == failure.was_killed
