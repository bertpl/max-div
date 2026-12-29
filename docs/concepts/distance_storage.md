# Distance storage

During search the solver reads pairwise distances constantly, and how they are stored is
selectable on the builder:

```python
from max_div.solver import DistanceStorageType

solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(seconds(5))
    .with_distance_storage(DistanceStorageType.FULL_MATRIX)  # optional; AUTO is the default
    .build()
)
```

- **`FULL_MATRIX`** — a full `n x n` matrix of float32 values, so reading a distance is a contiguous
  row scan. A problem built via `from_distances` from a condensed vector is expanded into this
  layout, at twice the memory of the condensed input.
- **`LAZY`** — no stored distances at all: each distance is computed on demand from the vectors.
  Slower per distance, but removes the O(n²) memory requirement entirely, so much larger problems
  become feasible. Available only when the problem is built from vectors; selecting `LAZY` for a
  problem built via `from_distances` makes `build()` raise a `ValueError`.
    - A [custom distance function](glossary.md#custom-distance-function) works with `LAZY` too, so a distance that max-div does not implement does not need a full matrix.
- **`FULL_MATRIX_16BIT`** — a full `n x n` matrix with 16 bits per distance, which takes half the memory of `FULL_MATRIX`, and rounds each distance by at most 0.025%, or by more when the distance is [very small](#choosing-a-storage-type).
- **`AUTO`** (default) — picks `FULL_MATRIX` or `LAZY` per distance:
    - **Vector problems:** a full matrix for every distance when all the full matrices together fit in half of the total RAM, since reading a distance from a full matrix is faster than computing it under any metric.
        - **When the matrices do not all fit,** the distances that are most expensive to compute get the full matrices and the rest are lazy; an `along_axis` distance is the cheapest to compute, so it is the first to stay lazy.
    - **Problems built via `from_distances`:** always the full matrix.

    The resolved storage type per distance is reported in the solution summary, e.g. `storage=full_matrix (L2)`, or `storage=full_matrix (user distances)` for a problem built via `from_distances` — pin a storage type explicitly to override.

## I. Choosing a storage type { #choosing-a-storage-type }

| | `FULL_MATRIX` | `FULL_MATRIX_16BIT` | `LAZY` |
|---|---|---|---|
| Memory per pair of items | 8 bytes | 4 bytes | none |
| Rounding error per distance | none | up to 0.025% | none |
| Before the search starts | computes every distance | computes every distance twice | nothing |
| During the search | fast | about as fast as `FULL_MATRIX` | slower, most for metrics that are expensive to compute |
| Chosen by `AUTO` | when it fits in half of the RAM | never | when a full matrix does not fit in half of the RAM |

A full matrix holds each pair of items twice, so 8 bytes per pair are 4 bytes per matrix element. The rounding error is relative to the distance that `FULL_MATRIX` stores.

For `FULL_MATRIX_16BIT`, max-div computes each distance once to find the largest one, which determines how the distances are rounded, and once more to fill the matrix.

**`FULL_MATRIX_16BIT` is meant for problems that are too large for `FULL_MATRIX`**, and for which `LAZY` is slow. A 16-bit matrix fits about 1.4 times as many items as a 32-bit one in the same memory:

```python
solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(minutes(10))
    .with_distance_storage(DistanceStorageType.FULL_MATRIX_16BIT)
    .build()
)
```

- **Very small distances keep fewer digits.** The error of 0.025% holds for distances down to about a billionth of the largest one. With `l2s_euclidean_squared()`, which gives squared distances, that limit is about 1/32,000 of the largest Euclidean distance.
- **Only a distance of 0 is stored as 0.** A distance that is too small for the format is stored as the smallest value above 0, so different items never look like duplicates.
- **Invalid distances raise an error.** `solve()` raises a `ValueError` when the metric gives an infinite, NaN or negative distance, because a 16-bit matrix cannot hold one. Distances that you supply are checked earlier, when you create the problem.

### A storage type per distance { #storage-type-per-distance }

A solve with a [hybrid diversity metric](diversity.md#hybrid-diversity-metrics) can use several distances. The storage type that you choose applies to all of them. To store some of them differently, pass `with_distance_storage` a `per_distance` argument that maps their distance metrics to storage types:

```python
cheap_metric = DistanceMetric.along_axis(0)
hybrid = HybridDiversityMetric.geomean_of(
    DiversityMetric.min_separation(),
    DiversityMetric.min_separation().over(cheap_metric),
)
problem = MaxDivProblem.new(vectors, k=100, diversity_metric=hybrid)

solver = (
    MaxDivSolverBuilder(problem)
    .with_preset(minutes(10))
    .with_distance_storage(
        DistanceStorageType.FULL_MATRIX_16BIT,
        per_distance={cheap_metric: DistanceStorageType.LAZY},
    )
    .build()
)
```

The solution summary then shows `storage=full_matrix_16bit (L2), lazy (axis 0)`. Choosing `LAZY` for a distance that is cheap to compute saves the memory of its matrix.

- **Every storage type works as the `storage_type` argument and in `per_distance`,** `AUTO` included. `AUTO` may fill up to half of the RAM with full matrices, and the matrices that you chose yourself count toward that half.
- **Each metric in `per_distance` must be one that the solve uses.** Otherwise, `build()` raises a `ValueError` that lists the solve's distances. The distances of a problem built via `from_distances` have no metric, so `per_distance` is not available there.

### Distances that you supply

For a problem built via `from_distances`, 16-bit storage is available except for a single solve on a square matrix, which max-div reads without copying. The memory below includes your own `float32` array, for `n` items:

| Your distances | Solve | `FULL_MATRIX` | `FULL_MATRIX_16BIT` |
|---|---|---|---|
| Square matrix | single | 4 n² bytes: the solver reads your matrix without copying it | not available: `build()` raises a `ValueError` |
| Square matrix | [parallel](parallel_solving.md) | 8 n² bytes | 6 n² bytes |
| Condensed vector | single or parallel | 6 n² bytes | 4 n² bytes |

## II. Memory limits { #memory-limits }

`build()` compares the memory for the distances with the total RAM of the machine:

- **The full matrices take 80% of the RAM or more:** `build()` issues a `DistanceStorageWarning`. The solve still runs, but it can become much slower if the operating system runs short of memory.
- **The full matrices take more than the RAM:** `build()` raises a `ValueError`.

Both messages name the storage types that need less memory. The check does not count what other programs or your own arrays take, so for `from_distances`, subtract your own array from the figures in the table above. Import `DistanceStorageWarning` from `max_div.solver` to filter the warning.

## III. Reproducibility { #reproducibility }

**On one machine, with the same installed versions — max-div's and numba's — and the same
storage type, a seeded solve on an iteration budget is exactly reproducible**: run it again and you
get the same selection, bit for bit.

On a time budget, how many iterations fit depends on the machine's load, so a repeated solve can
differ.

**Change the max-div version, the numba version or the storage type, and you may get a different — equally diverse — selection.**
Distances are accumulated sums, and the compiler is allowed to reorder such a sum to vectorize it;
how it does so depends on the processor and on the numba version that compiled the distance functions, which
is why a numba upgrade counts here as much as a max-div one. The resulting differences are in the
last bits, but the search is a chaotic process, so one differing comparison can send it down a
different path to an equally good answer. The difference is not a slightly different selection —
it is a different one of comparable quality.

Two practical consequences:

- **`AUTO` picks a storage type from available memory**, so the same problem can resolve differently on
  a machine with more or less RAM. Pin the storage type explicitly if you want that variable removed —
  though on its own that does not make results portable across different machines.
- **Comparing runs meaningfully** means comparing achieved diversity, not selected indices.

(With a time budget, not an iteration budget, a faster storage type also completes more
iterations — the machine-dependence that any time budget carries.)
