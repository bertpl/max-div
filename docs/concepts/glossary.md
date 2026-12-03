# Glossary

Terms used across the documentation, defined once. Each entry carries a stable anchor for linking.

[Anytime algorithm](#anytime-algorithm) ·
[Constraint group](#constraint-group) ·
[Constraint weight](#constraint-weight) ·
[Constraint-violation penalty](#constraint-violation-penalty) ·
[Custom distance function](#custom-distance-function) ·
[Dispersion](#dispersion) ·
[Distance metric](#distance-metric) ·
[Diversity contribution](#diversity-contribution) ·
[Diversity metric](#diversity-metric) ·
[Feasibility](#feasibility) ·
[Geometric-mean separation](#geometric-mean-separation) ·
[Guarantee type](#guarantee-type) ·
[Harmonic-mean separation](#harmonic-mean-separation) ·
[Hybrid diversity metric](#hybrid-diversity-metric) ·
[Hybrid term](#hybrid-term) ·
[Item](#item) ·
[Local search](#local-search) ·
[Max-min](#max-min) ·
[Max-sum](#max-sum) ·
[Overlapping constraints](#overlapping-constraints) ·
[Precomputed distances](#precomputed-distances) ·
[Preset](#preset) ·
[Score components](#score-components) ·
[Selection](#selection) ·
[Separation](#separation) ·
[Solver step](#solver-step) ·
[Swap](#swap) ·
[Vector](#vector)

## Anytime algorithm { #anytime-algorithm }

An algorithm that holds a valid answer at all times and keeps improving it for as long as it is
allowed to run, so it can be stopped at any moment and still return something usable. max-div is
anytime by design: you give it a time budget or an iteration count, and it returns the best
[selection](#selection) found within it. This is the property that distinguishes it from
single-shot pickers, which produce one answer in one pass and cannot use a larger budget — see
[Comparison with Other Tools](../benchmarks/third_party/comparison.md).

## Constraint group { #constraint-group }

A set of [item](#item) indices, together with a minimum and/or maximum number of them that the
[selection](#selection) must contain. This is how fairness requirements are expressed: "at least 3
and at most 7 from this group". A group is defined purely by *which items belong to it* and never
by their coordinates, so constraints apply identically whether the problem was built from vectors
or from [precomputed distances](#precomputed-distances). See
[Constraints](constraints.md).

## Constraint weight { #constraint-weight }

A per-group multiplier, 1 by default, scaling how much that group's violations move the
constraint component of the [score](#score-components). Raising one group's weight makes the
solver prioritize satisfying it when it cannot satisfy everything. Weights matter only in relation
to each other — scaling all of them changes nothing.

## Constraint-violation penalty { #constraint-violation-penalty }

How the size of a constraint violation translates into lost constraint score — linear by default,
or quadratic. Linear treats every unit of violation alike; quadratic punishes one large violation
far more than several small ones, which pushes the solver toward spreading its shortfalls when it
cannot satisfy everything.

## Custom distance function { #custom-distance-function }

A `numba.njit` function that you write to compute the distance between 2 [vectors](#vector), passed to `DistanceMetric.custom()` as the [distance metric](#distance-metric). If the function takes parameters after the 2 vectors, you pass their values in `params`. Unlike [precomputed distances](#precomputed-distances), it also works with [lazy distance storage](distance_storage.md). See [Getting Started](../getting_started.md#your-own-distances).

## Dispersion { #dispersion }

The operations-research term for the family of problems max-div solves: choose a subset that is
*spread out* under some measure of mutual distance. The literature on dispersion is where the
objectives below come from, and using its vocabulary is what makes results comparable with
published work. Note that "Maximum Diversity Problem" conventionally names one *specific*
dispersion objective — the [max-sum](#max-sum) one — so max-div's name should be read in
the broad sense. [Objectives & the diversity-problem landscape](objectives.md) maps each metric to
its literature family.

## Distance metric { #distance-metric }

The rule for measuring how far apart 2 items are: a built-in metric, such as Euclidean or cosine distance, or a [custom distance function](#custom-distance-function). The distance metric is chosen once per problem and determines every pairwise distance that the solver reads, so it is moot when distances are supplied as [precomputed distances](#precomputed-distances) instead.

The choice interacts with the [diversity metric](#diversity-metric): squared Euclidean and plain Euclidean, for instance, yield identical selections under [geometric-mean separation](#geometric-mean-separation), because squaring preserves the ordering of distances. See [Diversity & distance](diversity.md).

## Diversity contribution { #diversity-contribution }

A per-item number saying how much *that* item contributes to the current selection's diversity,
with higher meaning more. Which quantity it is depends on the objective's family: for the
separation-based objectives it is the item's [separation](#separation), and for
[max-sum](#max-sum) it is the item's mean distance to the other selected
items. Contributions are the intermediate layer between raw distances and the single diversity
number, and they are what the solver's heuristics read when deciding which items are worth
removing.

## Diversity metric { #diversity-metric }

The function that aggregates the *k* [diversity contributions](#diversity-contribution) into the
one scalar being maximized — a minimum, a mean, or a geometric mean. Choosing a diversity metric
*is* choosing the objective, and it changes what a good answer looks like rather than merely how
hard the solver works: see [max-min](#max-min), [max-sum](#max-sum), and
[geometric-mean separation](#geometric-mean-separation). A
[hybrid diversity metric](#hybrid-diversity-metric) is the exception: it combines the values of
several diversity metrics into one score, not the *k* contributions.

## Feasibility { #feasibility }

Whether a [selection](#selection) satisfies every [constraint group](#constraint-group). Because
the [score components](#score-components) put constraints strictly above diversity, the solver
always moves toward feasibility first and optimizes diversity only among equally feasible
selections. A problem whose constraints cannot all be met does not fail: it degrades to the
least-violating selection the solver can find, which is often the useful answer in practice.
Whether a fully satisfying selection exists at all can be settled separately with
`check_feasibility` -- see [Infeasible Constraints](constraints.md#infeasible-constraints).

## Geometric-mean separation (`geomean_separation()`) { #geometric-mean-separation }

Maximize the *geometric mean* of the selected items' [separations](#separation) — max-div's
default, and the objective for which we have found no established name or other implementation in
the dispersion literature. Two readings help: it is the [max-sum](#max-sum) of
*log*-distances, and it is the **Nash social welfare** rule from fair-division theory applied to
spread. The benchmark pages write it `geomean-of-NN`. That makes it the principled middle ground
between
[max-min](#max-min), where only the worst-off item counts, and a plain mean, where only
the total counts. Every item's separation matters, one near-duplicate collapses the score, and no
single large separation can buy that back. The guide
[Why geometric-mean separation is the default objective](../guides/geomean_separation.md) shows
this on four small examples.

## Geometric pseudo-quantile separation (`gpq_separation(q)`) { #geometric-pseudo-quantile-separation }

Maximize a geometric mean of the selected items' [separations](#separation) in which the smaller a
separation, the larger its weight. The quantile level `q`, from 0 to 0.5, sets how much extra weight the
smaller separations get: `q=0` is [max-min](#max-min), and `q=0.5` is
[geometric-mean separation](#geometric-mean-separation).

The [objectives page](objectives.md#gpq_separation-between-p-dispersion-and-nash-social-welfare)
explains the name.

## Harmonic-mean separation (`harmonic_mean_separation()`) { #harmonic-mean-separation }

Maximize the *harmonic mean* of the selected items' [separations](#separation): their count over
the sum of their reciprocals. It sits between [geometric-mean separation](#geometric-mean-separation)
and [max-min](#max-min) in how much a close pair lowers the score: every item still counts, as
under the geometric mean, but a small separation weighs more, and one zero separation makes the
score zero.

## Guarantee type { #guarantee-type }

What a tool promises about the quality of its answer, which is the only fair basis for comparing
tools of different kinds:

- **Proven optimum** — the answer is optimal and the solver can prove it, typically only at small
  problem sizes.
- **Approximation** — the answer is provably within a stated factor of optimal; greedy
  farthest-point construction is within a factor 2 for [max-min](#max-min).
- **Heuristic** — no bound, but good answers in practice; max-div is here.
- **Sampler** — draws diverse subsets from a distribution rather than maximizing anything, so
  "quality" does not mean the same thing.

## Hybrid diversity metric { #hybrid-diversity-metric }

A [diversity metric](#diversity-metric) built from several diversity metrics, its
[terms](#hybrid-term), whose values are aggregated into one score. The supported aggregations are a
weighted geometric mean, a weighted arithmetic mean and a weighted minimum. Each term gets a weight,
whose meaning depends on the aggregation — see [Weights](diversity.md#hybrid-weights).

A hybrid rewards a selection that is spread in several senses at once, for example in the full space and
along each coordinate. See [Hybrid diversity metrics](diversity.md#hybrid-diversity-metrics).

## Hybrid term { #hybrid-term }

One component of a [hybrid diversity metric](#hybrid-diversity-metric): a
[diversity metric](#diversity-metric) over one [distance metric](#distance-metric), written
`DiversityMetric.min_separation().over(DistanceMetric.along_axis(0))`, or a bare `DiversityMetric`
such as `DiversityMetric.min_separation()`, which uses the problem's own distance metric.

## Item { #item }

One of the *n* candidates the solver chooses from — the unit that gets selected, that
[constraint groups](#constraint-group) range over, and that a [selection](#selection) is made of.
*Item* is deliberately geometry-free: a problem may be defined by [vectors](#vector) or by
[precomputed distances](#precomputed-distances) alone, and in the latter case items have
no coordinates at all.

## Local search { #local-search }

The optimization approach max-div uses: start from some [selection](#selection) and repeatedly
make small modifications, keeping those that improve the [score](#score-components). It offers no
guarantee of finding the best possible selection — the [guarantee type](#guarantee-type) is
*heuristic* — but it improves steadily with the budget it is given, which is what makes the solver
[anytime](#anytime-algorithm). Each modification is a [swap](#swap).

## Max-min (`min_separation()`) { #max-min }

Maximize the smallest [separation](#separation) in the selection — equivalently, push the two
closest selected items as far apart as possible. Classically the **p-dispersion** problem, and the
oldest and best-studied objective in the family. Its characteristic difficulty is that the score
depends on one pair only, so most [swaps](#swap) leave it unchanged and the solver needs
tie-breakers to make progress.

## Max-sum (`mean_pairwise_distance()`) { #max-sum }

Maximize the mean (equivalently, total) distance over all selected *pairs* — the objective the
literature calls **the** Maximum Diversity Problem, and the one with the largest body of published
benchmark results. It maximizes total spread and, unlike every separation-based objective, does
not penalize near-duplicates as such: two nearly identical items can both be kept if both sit far
from everything else.

## Overlapping constraints { #overlapping-constraints }

[Constraint groups](#constraint-group) that share items, so one item can count toward several
requirements at once — for example a demographic group and a geographic region. max-div supports
these directly, which is unusual: most alternative tools support either no selection constraints
or only a partition into disjoint strata. See [Constraints](constraints.md).

## Precomputed distances { #precomputed-distances }

Pairwise distances supplied directly, instead of [vectors](#vector) for max-div to compute them
from — one of the 2 ways to use a distance that max-div does not implement, the other being a
[custom distance function](#custom-distance-function). Either a square *n*×*n* symmetric matrix
or a condensed array of the *n*(*n*−1)/2 unique values (the layout
`scipy.spatial.distance.pdist` returns) is accepted. The solver reads from a full *n*×*n* matrix
throughout, which makes each [swap](#swap) cheap, so a condensed input is expanded into one (see
[distance storage](distance_storage.md)). That matrix is also the memory bottleneck: it grows
with the square of *n*, so problem size is limited by memory long before it is limited by solving
time.

## Preset { #preset }

A named bundle of solver configuration — an initialization strategy, one or more optimization
strategies, and how long each runs — so that a working solver is one call rather than a tuning
exercise. The presets trade setup cost against answer quality and are the recommended starting
point; the underlying [solver steps](#solver-step) remain configurable for anyone who needs them.

## Score components { #score-components }

Every selection is scored on four components compared in **strict priority order**: selection
size, then [constraint](#feasibility) satisfaction, then diversity, then diversity tie-breakers. A
selection that is better on an earlier component wins regardless of how much worse it is on a
later one — the comparison is lexicographic, not a weighted sum. This is what lets the solver
pursue feasibility and diversity at once without either drowning out the other. See
[Scoring](scoring.md).

## Selection { #selection }

The subset of *k* [items](#item) currently chosen — what the solver maintains, modifies via
[swaps](#swap), and ultimately returns. *k* is fixed by the problem, so the solver's job is
choosing *which* items rather than how many.

## Separation { #separation }

For a selected item, the distance to its nearest neighbor *within the selection* — not within the
whole dataset. High separation means the item sits well away from everything else selected; low
separation means something else selected is close to it. Separation is the
[diversity contribution](#diversity-contribution) that the `*_SEPARATION` metrics aggregate, and it
is maintained incrementally as items are added and removed rather than recomputed after every
[swap](#swap). See [Diversity & distance](diversity.md).

## Solver step { #solver-step }

One stage of the solving pipeline, with its own strategy and its own duration. A run is exactly one
**initialization step**, which builds the first [selection](#selection), followed by one or more
**optimization steps**, which improve it by [local search](#local-search). Splitting a run into
steps is what allows a fast, broad phase to be followed by a slower, more careful one — which is
how the [presets](#preset) are built. See [The solve pipeline](solve_pipeline.md).

## Swap { #swap }

The single move of max-div's [local search](#local-search): remove one or more items from the
[selection](#selection), add the same number of replacements, and keep the result only if the
[score](#score-components) improves. How many items move at once is the *swap size*; some
strategies adapt it during the run, since small swaps stop paying off once the selection is
already good, while large ones cost more per iteration.

## Vector { #vector }

The coordinates of an [item](#item), when the problem has any. A vector-defined problem takes an
*n*×*d* array and computes distances from it with the chosen
[distance metric](#distance-metric); a problem built from
[precomputed distances](#precomputed-distances) has distances but no vectors. Use *vector*
only where the coordinates themselves matter — how distances are computed, or what gets passed in
— and [item](#item) everywhere the selection is what is being discussed.

## Worker group { #worker-group }

A set of parallel workers that share their best selection while solving: the members exchange
selections at fixed iteration counts, and at each exchange a member adopts the group's best
selection so far when that selection scores better than the member's own.

Groups never communicate with each other, so each group explores independently and the best worker
over all groups wins. The parallel-metaheuristics literature calls this concept an *island*; the
documentation and API say "worker group" throughout as the more accessible name.

By default the grouping is dynamic — it consolidates from one group per worker toward a single
all-worker group as the solve progresses; an explicit `n_groups` keeps the groups fixed. See
[Parallel solving](parallel_solving.md).
