"""A worker sends back a result or a failure, and `WorkerResult.best` picks the winner among the results.

A worker reports once, when it finishes, so the result carries its whole solution, not a trimmed
selection and score.

A worker whose solve raises reports a `WorkerFailure` instead, so the parent can name which worker
failed and why.  For a worker whose process stops before it reports, the parent creates the
`WorkerFailure` itself, from the exit code of the process.
"""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from max_div._core.solver._duration import Elapsed
from max_div._core.solver._score import Score
from max_div._core.solver._solution import MaxDivSolution

from ._worker_group_change import WorkerGroupChange

# On Linux and macOS, Python reports exit code -N for a process that signal N killed; signal 9 is SIGKILL.
EXIT_CODE_SIGKILL = -9


@dataclass(frozen=True)
class WorkerFailure:
    """A failure records which worker returned no result, and why.

    There are 2 cases, and the field for the other case is None:

    - The worker raised an exception: `traceback_text` holds its full traceback.
    - The worker's process stopped before it reported: `exit_code` holds the exit code of the process.

    `error` is set in both cases: it holds the `repr` of the exception, or a short text that says what
    happened to the process.
    """

    # Linux kills a process with SIGKILL when memory runs out, so a lack of memory is the likely cause.
    LIKELY_CAUSE_OF_SIGKILL: ClassVar[str] = "The OS may have killed a worker because memory ran out."

    worker_index: int
    error: str
    traceback_text: str | None = None
    exit_code: int | None = None

    @property
    def error_details(self) -> str:
        """Return the full traceback, or how the worker's process stopped, plus the likely cause if it was killed."""
        if self.traceback_text is not None:
            return self.traceback_text
        elif self.exit_code == EXIT_CODE_SIGKILL:
            return f"{self.error}\n{self.LIKELY_CAUSE_OF_SIGKILL}"
        else:
            return self.error

    # --------------------------------------------------------------------------
    #  Over every worker's failure
    # --------------------------------------------------------------------------
    @staticmethod
    def summarize(failures: list["WorkerFailure"], *, n_workers: int) -> str:
        """Return which of the `n_workers` workers failed and why, with the likely cause if any was killed."""
        failed_workers = ", ".join(f"{failure.worker_index} ({failure.error})" for failure in failures)
        summary = (
            f"{len(failures)} of {n_workers} parallel workers failed and were left out "
            f"of the result: worker(s) {failed_workers}."
        )
        if any(failure.exit_code == EXIT_CODE_SIGKILL for failure in failures):
            summary += f" {WorkerFailure.LIKELY_CAUSE_OF_SIGKILL}"
        return summary

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def from_exit_code(cls, *, worker_index: int, exit_code: int | None) -> "WorkerFailure":
        """Return the failure of a worker whose process stopped with this exit code before it reported."""
        what_happened = "was killed by the OS" if exit_code == EXIT_CODE_SIGKILL else "stopped unexpectedly"
        return cls(
            worker_index=worker_index,
            error=f"process {what_happened} (exit code {exit_code}) and hence didn't return a result",
            exit_code=exit_code,
        )


@dataclass(frozen=True)
class WorkerResult:
    """A result records which worker ran, with which seed, when it started, what it reached, and what it regrouped.

    `t_start` is the `time.monotonic()` reading the worker took just before its solve started; the
    parent uses it to place this worker's checkpoints and worker group changes next to the other
    workers' (see `SharedSolveTimeline`). `worker_group_changes` are the group dissolutions within
    this worker's exchange partition, with `elapsed` counted from the worker's own start.
    """

    worker_index: int
    seed: int
    t_start: float
    solution: MaxDivSolution
    worker_group_changes: list[WorkerGroupChange] = field(default_factory=list)

    @property
    def score(self) -> Score:
        """Return the score of the solution this worker reached."""
        return self.solution.score

    @property
    def i_selected(self) -> NDArray[np.int32]:
        """Return the items this worker selected."""
        return self.solution.i_selected

    @property
    def elapsed(self) -> Elapsed:
        """Return the time and iterations this worker spent."""
        return self.solution.duration

    # --------------------------------------------------------------------------
    #  Over every worker's result
    # --------------------------------------------------------------------------
    @staticmethod
    def earliest_start_time(results: list["WorkerResult"]) -> float:
        """Return the earliest worker start time: the zero of the axis that a parallel solution's checkpoints share."""
        return min(result.t_start for result in results)

    @staticmethod
    def best(results: list["WorkerResult"], failures: list[WorkerFailure] | None = None) -> "WorkerResult":
        """Return the highest-scoring result, ties going to the lowest worker index.

        The same seeds give the same winner every run, whichever worker reports first.

        Args:
            results: what each worker reported; workers that failed are simply absent.
            failures: the failures of the workers without a result, if any; when every worker failed, the
                raised error includes the `error_details` of the first one, so the cause is visible.

        Raises:
            ValueError: If no results were collected, which means every worker failed.
        """
        if not results:
            detail = ""
            if failures:
                detail = f"\n\nWorker {failures[0].worker_index}'s failure:\n{failures[0].error_details}"
            raise ValueError(f"A parallel solve returned no results at all; every worker failed to report one.{detail}")
        return max(results, key=lambda result: (result.score, -result.worker_index))
