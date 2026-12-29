"""Define the storage types, the user's choice of them for a solve, and the per-store types that a solve resolves to."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from max_div._core.metrics._distance import DistanceMetric, DistanceSpec, VectorDistanceSpec


class DistanceStorageType(StrEnum):
    """A `DistanceStorageType` names how the solver stores pairwise distances during search.

    `AUTO` (the default) lets max-div decide: the distances that are most expensive to compute get a
    full matrix, as long as all full matrices together fit in `AUTO_MEMORY_FRACTION` of physical RAM, and the
    rest are computed on demand.  Full matrices that the user chose for other distances count toward that
    fraction.

    `DistanceStoragePlan._decide_storage_types` holds the policy.  The resolved storage type is reported in
    the solution summary.

    Pinning a storage type overrides the policy — `LAZY` requires vectors, so it is unavailable for
    distance-input problems.  A condensed distance input is expanded to a full matrix, which
    under `FULL_MATRIX` takes twice the memory of the input.

    `FULL_MATRIX_16BIT` halves the memory of a full matrix, and rounds each distance by at most 0.025%, or
    by more when the distance is below about a billionth of the largest one.  `AUTO` never picks it.

    `FULL_MATRIX_16BIT` is unavailable for a single solve over a square distance matrix: that solve reads
    the user's own matrix, so a 16-bit one would only add memory.
    """

    AUTO = "auto"
    FULL_MATRIX = "full_matrix"
    FULL_MATRIX_16BIT = "full_matrix_16bit"
    LAZY = "lazy"


@dataclass(frozen=True)
class DistanceStorageChoice:
    """A distance storage choice holds the storage types that the user chose for the distances of a solve."""

    # Every distance that `per_distance` does not name has this storage type, possibly AUTO.
    default_storage_type: DistanceStorageType = DistanceStorageType.AUTO
    # `per_distance` maps a distance metric to the storage type of its distances, possibly AUTO.
    per_distance: Mapping[DistanceMetric, DistanceStorageType] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy `per_distance`, so that a later change to the caller's mapping does not change this choice."""
        object.__setattr__(self, "per_distance", dict(self.per_distance))

    def storage_types_of(self, declared_specs: Sequence[DistanceSpec]) -> list[DistanceStorageType]:
        """Return the storage type that the user chose for each declared spec, possibly AUTO.

        Raises:
            ValueError: If `per_distance` names a metric that is not the metric of any declared spec, or if the
                choice is LAZY and no declared spec is a vector distance spec (a distance-input problem), which
                leaves no vectors to compute distances from.
        """
        used_metrics = {spec.metric for spec in declared_specs if isinstance(spec, VectorDistanceSpec)}
        unused_labels = [metric.label for metric in self.per_distance if metric not in used_metrics]
        if unused_labels:
            raise ValueError(
                f"per_distance names metrics that this solve does not use: {', '.join(unused_labels)}. "
                f"Its distances are: {', '.join(spec.label for spec in declared_specs)}."
            )

        storage_types = []
        for spec in declared_specs:
            if isinstance(spec, VectorDistanceSpec):
                storage_types.append(self.per_distance.get(spec.metric, self.default_storage_type))
            else:
                storage_types.append(self.default_storage_type)

        has_vectors = any(isinstance(spec, VectorDistanceSpec) for spec in declared_specs)
        if DistanceStorageType.LAZY in storage_types and not has_vectors:
            raise ValueError(
                "Lazy distance storage computes distances from vectors, which a distance-input "
                "problem does not have; choose FULL_MATRIX, or construct the problem from vectors."
            )
        return storage_types


@dataclass(frozen=True)
class DistanceStorageTypes:
    """Record how each of a solve's distance stores was stored: its label paired with the resolved storage type.

    `per_store` has one entry per store, in the order in which the distance specs first appear across the
    objectives, starting with the primary objective.  The label is the store's distance spec label: a metric's
    label such as `L2`, or `user distances` for the distances that a distance-input problem was given.
    """

    per_store: tuple[tuple[str, DistanceStorageType], ...] = ()

    def __str__(self) -> str:
        """Group by storage type, listing each type's labels: `full_matrix (L1, L2), lazy (geomean)`."""
        labels_by_type: dict[DistanceStorageType, list[str]] = {}
        for label, storage_type in self.per_store:
            labels_by_type.setdefault(storage_type, []).append(label)
        return ", ".join(
            f"{storage_type.value} ({', '.join(labels)})" for storage_type, labels in labels_by_type.items()
        )
