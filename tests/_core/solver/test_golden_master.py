"""Bit-exact golden master over seeded solves.

Permanent determinism guard: solves a matrix of preset x benchmark problem x seed and compares
the full deterministic output (final selection + all score checkpoints) against committed
expected data, with exact equality. Any drift is a regression, unless it comes from an
intentional numeric change, in which case the expected data must be regenerated in the same
change (see below) so the drift is explicit.

What it guards is the *search*: the RNG, the scoring, the swap sequence, the tie-breaks. It
deliberately does not guard distance computation, and is built so it cannot. Each case is
solved from a precomputed distance matrix, so no pairwise distance function runs during the
solve, and that matrix is built here with plain numpy, not through the library's own pairwise
distance functions. Distance computation is guarded separately, by the cross-backend agreement
tests.

That separation is what keeps this guard meaningful. A compiler is free to reassociate the
sums inside a pairwise distance function, and reassociation is target- and toolchain-dependent — so a
bit-exact pin over computed distances would go red on a new numba release or a different CPU
for reasons that are not regressions, and the habit of regenerating it to restore a green
build would leave it guarding nothing.

JIT-compiled and NUMBA_DISABLE_JIT execution produce identical selections but slightly different
score floats (float32 register arithmetic vs numpy's float64 scalar promotion), while each
JIT setting is bit-stable across runs. The expected data is therefore committed per JIT setting,
and the test asserts against the dataset of the current JIT setting:

- 'nojit' (interpreted) output is environment-independent (verified across platforms and
  Python versions), so it is asserted unconditionally — including on the jit-off CI jobs.
- 'jit' output depends on numba's codegen, which varies with the Python and numba versions
  (numba compiles from Python bytecode, so two Python minors can round floats differently
  under the same numba) and with the CPU architecture that LLVM generates code for.

  The jit dataset therefore records the fingerprint of the environment it was generated in,
  and only a run in that environment can check the jit dataset: a change in numba's code
  generation caused by a new Python or numba version is not a regression of this codebase.

  So with JIT compilation on, the test runs only when the environment variable
  MAX_DIV_JIT_GOLDEN_MASTER is 1. The `[tool.ci-test-matrix]` table in pyproject.toml decides which
  CI jobs set it, and `JIT_GOLDEN_MASTER_ENV` in the Makefile sets it on a `make test` invocation
  whose PY and RESOLUTION match such a job.

  On a run with the variable set, every case errors on a fingerprint mismatch, because such a
  mismatch means that uv.lock pins other versions than the ones recorded in the jit dataset.

To regenerate the expected data (both JIT settings) after an intentional numeric change or a numba
upgrade in uv.lock:

    uv run --all-extras --python 3.14 python -m tests._core.solver.test_golden_master
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numba import config as numba_config
from numpy.typing import NDArray
from scipy.spatial.distance import squareform

from max_div._core.benchmark_problems import BenchmarkProblemFactory
from max_div._core.constraints import Constraint
from max_div._core.distance_storage import DistanceStorageType
from max_div._core.metrics import DistanceMetric, DiversityMetric
from max_div._core.problem import MaxDivProblem
from max_div._core.solver import MaxDivSolverBuilder, ParallelMaxDivSolverBuilder, SolverPreset, Verbosity
from max_div._core.solver._duration import iterations
from max_div._core.solver._parallel import ParallelMaxDivSolution
from max_div._core.solver._solution import MaxDivSolution

# ==================================================================================================
#  Matrix & expected data
# ==================================================================================================
PROBLEMS = ["U1", "U2", "U3", "U4", "C1", "C2", "C3", "C4", "C1+required"]

# "C1+required" is C1 with 1 more constraint, which requires 2 items in every selection: none of the benchmark
# problems has such an item, so without this problem the golden master would not cover the swaps that keep
# required items
REQUIRED_ITEMS_SUFFIX = "+required"
PRESETS = [SolverPreset.RANDOM, SolverPreset.GUIDED, SolverPreset.SMART, SolverPreset.THOROUGH]
SEEDS = [42, 123]

# small problems (PROBLEM_N) + tiny iteration budget: full matrix must stay
# fast with NUMBA_DISABLE_JIT, where these solves run interpreted
N_ITERATIONS = 30
PROBLEM_N = 100

# Parallel solves on an iteration budget repeat exactly, so the golden master also covers 2 parallel
# cases that exercise the exchange rules: a dynamic grouping, whose groups merge during the solve, and
# 1 fixed group. Each runs on 1
# problem, preset and seed, because every parallel case spawns its own worker processes.
PARALLEL_GROUPINGS = {
    "dynamic3": lambda builder: builder.with_workers(iterations(N_ITERATIONS), 3),
    "fixed2": lambda builder: builder.with_custom_worker_groups(iterations(N_ITERATIONS), 2, n_groups=1),
}
PARALLEL_PROBLEM = "U1"
PARALLEL_PRESET = SolverPreset.SMART
PARALLEL_SEED = 42

# 1 case solves from a 16-bit distance matrix, because the reads of its elements are compiled separately
CASE_16BIT = ("U1", SolverPreset.SMART, 42)

# with JIT compilation on, the test runs only on request (see the module docstring)
IS_JIT_GOLDEN_MASTER_REQUESTED = os.environ.get("MAX_DIV_JIT_GOLDEN_MASTER") == "1"


def _is_numba_jit_enabled() -> bool:
    """Return True when numba compiles, and False when NUMBA_DISABLE_JIT=1 runs the code interpreted."""
    return not numba_config.DISABLE_JIT


def _runtime_fingerprint() -> dict[str, str]:
    """Identify the properties of the runtime that jit-compiled numeric output depends on."""
    import numba

    # one name per architecture: macOS reports arm64 where Linux reports aarch64, and Windows
    # reports AMD64 where the others report x86_64
    machine = platform.machine().lower()
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "numba": numba.__version__,
        "cpu_architecture": {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine),
    }


def _data_file(is_numba_jit_enabled: bool) -> Path:
    """Return the expected data file for numba JIT compilation on or off."""
    suffix = "jit" if is_numba_jit_enabled else "nojit"
    return Path(__file__).parent / f"golden_master_data_{suffix}.json"


def _distances_from(vectors: NDArray[np.float32], metric: DistanceMetric) -> NDArray[np.float32]:
    """Build a distance matrix with plain numpy, independent of the library's own pairwise distance functions.

    The library's pairwise distance functions compile with `fastmath={"reassoc", "contract"}`, so
    their float bits change with the CPU and the numba version without any regression. Computing
    the matrix here keeps those changes out of this guard, which checks the search given fixed
    distances; `tests/_core/metrics/_distance/_store/test_bundle.py` checks the distance functions
    across backends. The result is quantized and symmetrized so the matrix is bit-identical on
    every machine — the same reasoning that quantizes the vectors below, applied one step later.
    """
    diff = vectors[:, None, :].astype(np.float64) - vectors[None, :, :].astype(np.float64)
    if metric == DistanceMetric.l1_manhattan():
        raw = np.abs(diff).sum(axis=-1)
    elif metric == DistanceMetric.linf_chebyshev():
        raw = np.abs(diff).max(axis=-1)
    elif metric == DistanceMetric.l2s_euclidean_squared():
        raw = (diff * diff).sum(axis=-1)
    else:  # euclidean, and cosine's pre-normalized rows reduce to it monotonically
        raw = np.sqrt((diff * diff).sum(axis=-1))
    matrix = np.round(raw, 4).astype(np.float32)
    matrix = np.minimum(matrix, matrix.T)  # exact symmetry, structurally rather than by tolerance
    np.fill_diagonal(matrix, np.float32(0.0))
    return np.ascontiguousarray(matrix)


def _problem(problem_name: str, is_condensed: bool = False) -> MaxDivProblem:
    """Return the benchmark problem on bit-identical inputs: quantized vectors and a numpy-built distance matrix.

    With `is_condensed`, the problem gets the distances as a condensed vector, not as a square matrix.

    When the name ends in REQUIRED_ITEMS_SUFFIX, the problem gets 1 more constraint, which requires the first and the
    last item in every selection.
    """
    benchmark_name = problem_name.removesuffix(REQUIRED_ITEMS_SUFFIX)
    generated = BenchmarkProblemFactory.construct_problem(
        benchmark_name, n=PROBLEM_N, diversity_metric=DiversityMetric.approx_geomean_separation()
    )
    constraints = list(generated.constraints)
    if problem_name.endswith(REQUIRED_ITEMS_SUFFIX):
        constraints.append(Constraint(int_set={0, PROBLEM_N - 1}, min_count=2, max_count=2))
    # quantize the vectors: problem generation may involve transcendental functions (e.g. a power
    # mapping) whose SIMD implementations differ ~1 ULP across CPU generations; rounding to a coarse
    # grid absorbs that, so the solver runs on bit-identical inputs on every machine
    vectors = np.round(generated.vectors, 2).astype(np.float32)
    distances = _distances_from(vectors, generated.distance_metric)
    return MaxDivProblem.from_distances(
        distances=squareform(distances) if is_condensed else distances,
        k=generated.k,
        diversity_metric=generated.diversity_metric,
        constraints=constraints,
    )


def _solve(problem_name: str, preset: SolverPreset, seed: int) -> MaxDivSolution:
    """Solve the single-solver case of the given problem, preset and seed."""
    solver = (
        MaxDivSolverBuilder(_problem(problem_name))
        .with_preset(iterations(N_ITERATIONS), preset)
        .with_seed(seed)
        .build()
    )
    return solver.solve(verbosity=Verbosity.SILENT)


def _solve_16bit() -> MaxDivSolution:
    """Solve the case of `CASE_16BIT`; the distances are condensed, because 16-bit storage refuses a square matrix."""
    problem_name, preset, seed = CASE_16BIT
    solver = (
        MaxDivSolverBuilder(_problem(problem_name, is_condensed=True))
        .with_distance_storage(DistanceStorageType.FULL_MATRIX_16BIT)
        .with_preset(iterations(N_ITERATIONS), preset)
        .with_seed(seed)
        .build()
    )
    return solver.solve(verbosity=Verbosity.SILENT)


def _solve_parallel(grouping_name: str) -> ParallelMaxDivSolution:
    """Solve the parallel case of the given grouping; every worker runs `PARALLEL_PRESET`, the default preset."""
    builder = ParallelMaxDivSolverBuilder(_problem(PARALLEL_PROBLEM)).with_seed(PARALLEL_SEED)
    return PARALLEL_GROUPINGS[grouping_name](builder).build().solve(verbosity=Verbosity.SILENT)


def _convert_solution_to_record(solution: MaxDivSolution) -> dict[str, Any]:
    """Extract the deterministic part of a solution (selection + score checkpoints, no wall-clock times)."""
    return {
        "i_selected": [int(i) for i in solution.i_selected],
        "score_checkpoints": [
            {
                "step_index": checkpoint.step_identity.step_index,
                "step": checkpoint.step_identity.step_name,
                "size": checkpoint.score.size,
                "constraints": checkpoint.score.constraints,
                "diversity": checkpoint.score.diversity,
                "div_tie_breakers": list(checkpoint.score.div_tie_breakers),
            }
            for checkpoint in solution.score_checkpoints
        ],
    }


def _convert_parallel_solution_to_record(solution: ParallelMaxDivSolution) -> dict[str, Any]:
    """Extract the deterministic part of a parallel solution: selection, worker scores and group changes, no times."""
    return {
        "i_selected": [int(i) for i in solution.i_selected],
        "worker_scores": [list(worker.score.as_tuple()) for worker in solution.workers],
        "worker_group_changes": [
            {
                "progress_fraction": change.progress_fraction,
                "dissolved_group": change.dissolved_group,
                "n_alive_groups_after": change.n_alive_groups_after,
                "group_best_scores": [[group, list(score)] for group, score in change.group_best_scores.items()],
                "reassignments": [[worker, group] for worker, group in change.reassignments.items()],
            }
            for change in solution.worker_group_changes
        ],
    }


def _case_key(problem_name: str, preset: SolverPreset, seed: int) -> str:
    return f"{problem_name}|{preset.name}|{seed}"


def _parallel_case_key(grouping_name: str) -> str:
    """Return the expected-data key of the parallel case of the given grouping."""
    return f"parallel|{grouping_name}|{_case_key(PARALLEL_PROBLEM, PARALLEL_PRESET, PARALLEL_SEED)}"


def _16bit_case_key() -> str:
    """Return the expected-data key of the case that solves from a 16-bit distance matrix."""
    return f"16bit|{_case_key(*CASE_16BIT)}"


# ==================================================================================================
#  Tests
# ==================================================================================================
@pytest.fixture(scope="module")
def expected_data() -> dict[str, Any]:
    """Load the expected data of the current JIT setting; fail if the jit data's fingerprint differs from this run's."""
    is_numba_jit_enabled = _is_numba_jit_enabled()
    dataset = json.loads(_data_file(is_numba_jit_enabled).read_text())
    runtime_fingerprint = _runtime_fingerprint()
    if is_numba_jit_enabled and dataset["fingerprint"] != runtime_fingerprint:
        pytest.fail(
            f"the jit expected data was generated with {dataset['fingerprint']}, this run has {runtime_fingerprint}. "
            "After a numba upgrade in uv.lock, regenerate it with: "
            "uv run --all-extras --python 3.14 python -m tests._core.solver.test_golden_master. "
            "On another CPU architecture, skip it with: make test JIT_GOLDEN_MASTER_ENV="
        )
    return dataset


@pytest.mark.skipif(
    _is_numba_jit_enabled() and not IS_JIT_GOLDEN_MASTER_REQUESTED,
    reason="with JIT compilation on, the golden master runs only with MAX_DIV_JIT_GOLDEN_MASTER=1",
)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("problem_name", PROBLEMS)
def test_golden_master(problem_name: str, preset: SolverPreset, seed: int, expected_data: dict[str, Any]):
    """A seeded solve reproduces the expected data of the current JIT setting bit for bit."""
    # --- arrange ----------------------
    expected = expected_data["cases"][_case_key(problem_name, preset, seed)]

    # --- act --------------------------
    solution = _solve(problem_name, preset, seed)

    # --- assert -----------------------
    assert _convert_solution_to_record(solution) == expected  # exact equality, incl. float bits (see module docstring)


@pytest.mark.skipif(
    _is_numba_jit_enabled() and not IS_JIT_GOLDEN_MASTER_REQUESTED,
    reason="with JIT compilation on, the golden master runs only with MAX_DIV_JIT_GOLDEN_MASTER=1",
)
@pytest.mark.parametrize("grouping_name", list(PARALLEL_GROUPINGS))
def test_golden_master_parallel(grouping_name: str, expected_data: dict[str, Any]):
    """A seeded parallel solve on an iteration budget reproduces the expected data of the current JIT setting."""
    # --- arrange ----------------------
    expected = expected_data["cases"][_parallel_case_key(grouping_name)]

    # --- act --------------------------
    solution = _solve_parallel(grouping_name)

    # --- assert -----------------------
    assert _convert_parallel_solution_to_record(solution) == expected  # exact equality, incl. float bits


@pytest.mark.skipif(
    _is_numba_jit_enabled() and not IS_JIT_GOLDEN_MASTER_REQUESTED,
    reason="with JIT compilation on, the golden master runs only with MAX_DIV_JIT_GOLDEN_MASTER=1",
)
def test_golden_master_16bit(expected_data: dict[str, Any]):
    """A seeded solve from a 16-bit distance matrix reproduces the expected data of the current JIT setting."""
    # --- arrange ----------------------
    expected = expected_data["cases"][_16bit_case_key()]

    # --- act --------------------------
    solution = _solve_16bit()

    # --- assert -----------------------
    assert _convert_solution_to_record(solution) == expected  # exact equality, incl. float bits


# ==================================================================================================
#  Regeneration mode
# ==================================================================================================
def regenerate_for_current_jit_setting() -> None:
    """Recompute and overwrite the expected data file of the current JIT setting, for the full matrix."""
    records = {}
    for problem_name in PROBLEMS:
        for preset in PRESETS:
            for seed in SEEDS:
                records[_case_key(problem_name, preset, seed)] = _convert_solution_to_record(
                    _solve(problem_name, preset, seed)
                )
    for grouping_name in PARALLEL_GROUPINGS:
        records[_parallel_case_key(grouping_name)] = _convert_parallel_solution_to_record(
            _solve_parallel(grouping_name)
        )
    records[_16bit_case_key()] = _convert_solution_to_record(_solve_16bit())
    data_file = _data_file(_is_numba_jit_enabled())
    data = {"fingerprint": _runtime_fingerprint(), "cases": records}
    data_file.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {len(records)} cases to {data_file}")


if __name__ == "__main__":
    if "--current-jit-setting-only" in sys.argv:
        regenerate_for_current_jit_setting()
    else:
        # numba reads NUMBA_DISABLE_JIT at import time, so each JIT setting runs in its own interpreter
        for disable_jit in ("0", "1"):
            env = {**os.environ, "NUMBA_DISABLE_JIT": disable_jit}
            subprocess.run([sys.executable, "-m", __spec__.name, "--current-jit-setting-only"], env=env, check=True)  # noqa: S603 -- fixed args, script mode
