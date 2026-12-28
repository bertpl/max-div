"""Define the user's storage-type choice and the per-store types that a solve resolves to."""

from dataclasses import dataclass
from enum import StrEnum


class DistanceStorageType(StrEnum):
    """A `DistanceStorageType` names how the solver stores pairwise distances during search.

    `AUTO` (the default) lets max-div decide: the distances that are most expensive to compute get a
    full matrix while the matrices fit in `AUTO_MEMORY_FRACTION` of physical RAM, and the rest are
    computed on demand; `DistanceStoragePlan._decide_storage_types` holds the policy.  The resolved
    storage type is reported in the solution summary.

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
