# Getting Started

## Installation

```bash
pip install max-div
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add max-div
```

Python 3.12 and newer is supported, including free-threaded builds (3.14t), which are covered by
CI. On a free-threaded interpreter, install **numba 0.65 or newer** — earlier releases ship no
free-threaded wheels, so a lower pin will try to build numba from source. Note that
free-threading support means the package computes correctly on such an interpreter; the solver
itself is single-threaded.

max-div compiles its numerical functions with numba the first time they are used, and caches the compiled code on disk.

The first solve in a fresh environment therefore takes longer, from a few seconds to about a minute depending on the machine and on which solver features the solve uses; later runs load the compiled code from the cache.

To compile at a moment of your choice, for example when your application starts or before you time a solve, call [`max_div.numba_precompile()`](reference/solver/numba_precompile.md). It compiles every numba function of max-div, so that later solves in the same process compile nothing.

The one exception is a `DistanceMetric.custom()` metric: each one compiles a wrapper around its distance function, in under a second.

`max_div.numba_precompile()` compiles in parallel processes, each of which imports your main module again, so a script must call it under `if __name__ == "__main__":`, or pass `n_processes=1` to compile in this process only.

## Basic Usage

### 1. Define a problem

A Maximum Diversity Problem consists of a set of `n` [items](concepts/glossary.md#item) -- here,
vectors in `d` dimensions -- from which you want to select `k` that are as diverse as possible.

```python
import numpy as np
from max_div import MaxDivProblem, MaxDivSolverBuilder, seconds

# 200 random points in 5 dimensions
rng = np.random.default_rng(42)
vectors = rng.random((200, 5))

# Select 20 that maximize diversity
problem = MaxDivProblem.new(vectors, k=20)
```

Vectors are passed as a 2D numpy array.

### 2. Solve

Use the builder to configure and run the solver. The simplest approach is to just specify a
**time budget**. Here we don't specify a preset, so the default (`SMART`) is used:

```python
solver = MaxDivSolverBuilder(problem).with_preset(seconds(5)).build()
solution = solver.solve()
```

The solver will print progress as it runs. Pass `verbosity=Verbosity.SILENT` for silent operation, or
`verbosity=Verbosity.TABULAR` for a detailed progress table (the enum members are plain integers, so
plain `verbosity=0` and `verbosity=20` are accepted too).

### 3. Interpret the results

```python
# One-line summary
print(solution)
# MaxDivSolution: 20 items selected | diversity=0.7792 | storage=full_matrix (L2) | 5.17s (39_008 iterations)

# Indices of the selected items
print(solution.i_selected)       # e.g. array([ 3,  7, 14, ...], dtype=int32)

# The selected vectors themselves
selected_vectors = vectors[solution.i_selected]

# How long the solver ran
print(solution.duration)          # 5.17s (39_008 iterations)

# Multi-component score of the solution
print(solution.score)
# size=1.0000 | constraints=1.0000 | diversity=0.7792
```

The `score` has three main components, shown in strict priority order.
In a final solution, `size` is always 1.0. For an unconstrained problem, `constraints` is also
always 1.0:

- **`size`** -- 1.0 when exactly `k` items are selected
- **`constraints`** -- 1.0 when all fairness constraints are satisfied
- **`diversity`** -- the main diversity score (higher is better)

This priority ordering means that solutions with better constraint satisfaction will always be
preferred over solutions with higher diversity.


## Adding Fairness Constraints

Constraints let you enforce that a minimum and/or maximum number of selected items come from
specific subsets. This is useful for ensuring fair representation across groups.

```python
from max_div import Constraint, Verbosity

# Items 0-99 are "group A", items 100-199 are "group B"
# Require at least 8 and at most 12 from each group
constraints = [
    Constraint(int_set=set(range(0, 100)),   min_count=8, max_count=12),
    Constraint(int_set=set(range(100, 200)), min_count=8, max_count=12),
]

problem = MaxDivProblem.new(vectors, k=20, constraints=constraints)
solver = MaxDivSolverBuilder(problem).with_preset(seconds(5)).build()
solution = solver.solve(verbosity=Verbosity.SILENT)

print(solution)
# MaxDivSolution: 20 items selected | diversity=0.7702 | constraints: 2/2 satisfied | storage=full_matrix (L2) | ...
```

Note that the diversity is slightly lower than the unconstrained solution (0.7702 vs 0.7792) --
this is expected, since satisfying constraints restricts the search space.

Constraints can overlap -- a single item can belong to multiple constraint groups.

If constraints are infeasible (or jointly infeasible), the solver will not fail. Instead, it
gracefully finds the *least infeasible* solution -- the one that violates constraints as little as
possible. This follows naturally from the score's priority ordering: a higher constraint score always
outweighs a higher diversity score.


## Choosing Metrics

### Distance metrics

The distance metric determines how the distance between two vectors is measured.

```python
from max_div import DistanceMetric

problem = MaxDivProblem.new(
    vectors, k=20,
    distance_metric=DistanceMetric.l2_euclidean(),       # default
    # distance_metric=DistanceMetric.l1_manhattan(),
    # distance_metric=DistanceMetric.l2s_euclidean_squared(),
    # distance_metric=DistanceMetric.linf_chebyshev(),
    # distance_metric=DistanceMetric.cosine(),
    # distance_metric=DistanceMetric.minkowski(1.5),
    # distance_metric=DistanceMetric.custom(my_distance),  # your own numba function, see "Your own distances"
)
```

| Metric | Description |
|--------|-------------|
| `l2_euclidean()` | Standard Euclidean distance (default) |
| `l1_manhattan()` | Sum of absolute differences |
| `l2s_euclidean_squared()` | Squared Euclidean -- avoids the square root, produces identical solutions when used with `geomean_separation()` |
| `linf_chebyshev()` | Chebyshev distance -- the largest per-dimension difference |
| `cosine()` | Cosine distance (1 &minus; cosine similarity) -- angular, magnitude-invariant, for embedding-style vectors; zero vectors are rejected |
| `minkowski(p, root=True)` | Minkowski distance with caller-chosen power `p` > 0; `p` = 1, 2, inf resolve to the dedicated metrics above |
| `geometric_mean()` | Geometric mean of the per-dimension differences -- spreads a selection in every coordinate projection as well as in the full space; a shared coordinate gives distance zero |
| `l_minus_inf()` | L−∞ distance -- the smallest per-dimension difference; a shared coordinate gives distance zero |
| `along_axis(axis)` | Distance along one coordinate axis -- the absolute difference of that coordinate, every other coordinate ignored |
| `l2_and_projections(l2_scale=1.0, k=None)` | The smaller of the L−∞ distance and an L2 part: `l2_scale` times the L2 distance raised to the power of the number of dimensions, or, given `k`, `l2_scale` times the L2 distance times a factor set by `k` and the number of dimensions -- under `min_separation()`, spreads a selection along every axis and in the full space at once; pass `k` to give the spread along the axes and the spread in the full space equal weight; assumes vectors in the unit cube |
| `custom(distance_function, label=None, *, params=())` | Your own `numba.njit` function, called with 2 vectors followed by the values in `params`; `label` is the metric's name in `MaxDivSolution.diversity_objective_labels` (by default, the function's name, with any values in parentheses) -- see [Your own distances](#your-own-distances) |

#### Your own distances

If none of the built-in metrics fit, supply your own distances in one of 2 ways.

**A distance function.** Write a `numba.njit` function that takes 2 vectors, each a 1-D float32 array, and returns their distance. Pass the function to `DistanceMetric.custom()`:

```python
import numba
import numpy as np

@numba.njit(fastmath={"reassoc", "contract"})
def weighted_l1(a, b):
    acc = 0.0
    for c in range(a.shape[0]):
        acc += (c + 1) * abs(np.float64(a[c]) - np.float64(b[c]))
    return acc

problem = MaxDivProblem.new(vectors, k=20, distance_metric=DistanceMetric.custom(weighted_l1))
```

If your function takes parameters after the 2 vectors, such as a cap on each coordinate's difference, pass their values in `params`:

```python
@numba.njit(fastmath={"reassoc", "contract"})
def capped_l1(a, b, cap):
    acc = 0.0
    for c in range(a.shape[0]):
        acc += min(abs(np.float64(a[c]) - np.float64(b[c])), cap)
    return acc

metric = DistanceMetric.custom(capped_l1, params=(0.25,))
```

- **Each value is a bool, an int or a float.** numba compiles it into the function as a constant, so each new set of values costs a compilation of its own.
- **Values of different types give different metrics**, because numba compiles different code for each: `params=(1,)` and `params=(1.0,)` are 2 metrics.
- **The metric's default label shows the values**, here `capped_l1(0.25)`.

The metric works with every [distance storage](concepts/distance_storage.md) type, lazy storage included, so it also works for problems too large for a full distance matrix. The function must meet these conditions, none of which is checked:

- it returns a finite, non-negative value;
- it does not write to its arguments;
- it is safe to call from several threads at once.

max-div always passes the vector of the item with the lower index as the first argument, so each pair of items gets one consistent distance even when the function itself is not symmetric.

A custom function adds a function call to each distance computation, which a built-in metric avoids, so use a built-in metric when one computes the same distance. Compile the function with `fastmath={"reassoc", "contract"}`, as the built-in metrics are, to let numba vectorize its loop over the coordinates.

**A precomputed distance matrix.** If you already have the distances -- from a similarity function that numba cannot compile, or from another tool -- supply them directly instead of vectors. Both a square symmetric `(n, n)` matrix and a condensed vector (as produced by `scipy.spatial.distance.pdist`) are accepted:

```python
problem = MaxDivProblem.from_distances(distance_matrix, k=20)
```

A problem built this way always stores the full matrix, so memory limits its size.

Everything else -- diversity metrics, constraints, solver configuration -- works identically for
problems built from vectors and problems built from distances.

### Diversity metrics

The diversity metric defines what "diverse" means for the selected subset. It operates on the
*separation* of each selected item -- its distance to its nearest neighbor in the selection.
A well-spread selection will have high separations across all items; a clustered selection will
have low separations for the items that are close together.

```python
from max_div import DiversityMetric

problem = MaxDivProblem.new(
    vectors, k=20,
    diversity_metric=DiversityMetric.geomean_separation(),   # default
    # diversity_metric=DiversityMetric.min_separation(),
    # diversity_metric=DiversityMetric.mean_separation(),
    # diversity_metric=DiversityMetric.approx_geomean_separation(),
)
```

| Metric | Description | Best for |
|--------|-------------|----------|
| `geomean_separation()` | Geometric mean of all separations (default) | General use -- balances spread across all selected items |
| `min_separation()` | Minimum separation (= p-dispersion) | When the closest pair matters most |
| `mean_separation()` | Arithmetic mean of all separations | When total spread is the objective |
| `approx_geomean_separation()` | Fast approximation of `geomean_separation()` | Large-scale problems where speed matters |
| `harmonic_mean_separation()` | Harmonic mean of all separations | When a close pair should weigh more than under the geomean, without the many equal scores that the minimum produces |
| `gpq_separation(q)` | Geometric mean of the separations with the most weight on the smallest; the minimum at `q=0`, the geometric mean at `q=0.5` | When the closest pairs should weigh more than under the geomean, by an amount that `q` sets |

To spread a selection in several senses at once, for example in the full space and along each coordinate, combine several diversity metrics into a [hybrid diversity metric](concepts/diversity.md#hybrid-diversity-metrics).


## Solver Presets

Presets configure the initialization and optimization strategies. All presets accept a
**time budget** (via `seconds()`, `minutes()`, `hours()`) or an **iteration count**
(via `iterations()`).

```python
from max_div import SolverPreset, minutes, iterations

# Using a named preset
solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(minutes(2), preset=SolverPreset.SMART)
    .build()
)

# Or using iteration count instead of wall-clock time
solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(iterations(10_000))
    .build()
)
```

By default the budget covers the **optimization only** — computing the distances and initializing come on top. `with_end_to_end_budget()` changes that:

- the same time budget covers the **whole solve**, and the optimization gets whatever time remains after setup — the store build and initialization have no budgets of their own (they always run to completion), so the optimization step is the only place remaining time can be applied;
- when setup consumed everything, the optimization is skipped with a `SolverBudgetWarning` and the result is the initialization's selection;
- an iteration count cannot be an end-to-end budget.

```python
# the whole solve — distances, initialization and optimization — within two minutes
solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(minutes(2), preset=SolverPreset.SMART)
    .with_end_to_end_budget()
    .build()
)
```

| Preset | Description |
|--------|-------------|
| `RANDOM` | Baseline -- random initialization + random swap optimization. Fast but lower quality. |
| `GUIDED` | Distance-guided swaps -- biased towards removing low-separation items and adding high-separation ones. |
| `SMART` | **Default.** Adaptive swap-based optimization that learns which swap sizes and candidate selection strategies work best. |
| `THOROUGH` | Like `SMART` but with wider parameter ranges, exploring more of the search space at the cost of slower convergence. Best for long runs. |

As a rule of thumb, `SMART` (the default) is a good starting point. Use `THOROUGH` for long runs
(minutes to hours) where you want the best possible solution quality. Use `RANDOM` or `GUIDED` as
baselines for comparison.

The time budget should be chosen relative to the problem size. A good starting point is to give the
solver at least `10 * k` to `100 * k` iterations.


## Reproducibility

A solve on an iteration budget is deterministic for a given seed: it returns the same selection
every time, as long as these stay the same:

- the machine;
- the installed versions;
- the [distance storage](concepts/distance_storage.md#reproducibility) type.

On a time budget, how many iterations fit depends on the machine's load, so results can differ
between runs. Change the seed to get different solutions:

```python
solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(iterations(40_000))
    .with_seed(123)
    .build()
)
```

A parallel solve on an iteration budget is reproducible too; see [Seeds and reproducibility](concepts/parallel_solving.md#seeds-and-reproducibility).

Solving several times with different seeds and keeping the best result is a simple way to improve
quality; [`ParallelMaxDivSolverBuilder`](concepts/parallel_solving.md) does exactly that, running the seeds at
once over a single shared copy of the distances or vectors.


## Next Steps

- **[Concepts](concepts/solve_pipeline.md)** -- how the solver pipeline, scoring, constraints, and diversity metrics work under the hood
- **[API Reference](reference/solver/MaxDivSolverBuilder.md)** -- full details on all configuration options
- **[Benchmark Results](benchmarks/index.md)** -- see how different strategies and presets perform across various test problems
- **[CLI](cli.md)** -- run benchmarks and solve problems from the command line
