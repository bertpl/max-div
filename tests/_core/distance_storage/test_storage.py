import re

import pytest

from max_div._core.distance_storage import DistanceStorageChoice, DistanceStorageType, DistanceStorageTypes
from max_div._core.metrics import DistanceMetric
from max_div._core.metrics._distance import DistanceSpec, FullMatrixDistanceSpec, VectorDistanceSpec


def test_storage_values_are_the_labels_users_see():
    """The enum values are the strings the solution summary reports and users may pass."""
    # --- act / assert -----------------
    assert [storage_type.value for storage_type in DistanceStorageType] == [
        "auto",
        "full_matrix",
        "full_matrix_16bit",
        "lazy",
    ]


@pytest.mark.parametrize(
    "per_store, expected",
    [
        (
            (
                ("L1", DistanceStorageType.FULL_MATRIX),
                ("L2", DistanceStorageType.FULL_MATRIX),
                ("geomean", DistanceStorageType.LAZY),
            ),
            "full_matrix (L1, L2), lazy (geomean)",
        ),
        ((("user distances", DistanceStorageType.FULL_MATRIX),), "full_matrix (user distances)"),
        ((), ""),
    ],
    ids=["grouped-by-type", "given-distances", "empty"],
)
def test_summary_groups_labels_by_storage_type(per_store, expected):
    """Group the store labels by storage type; a record with no stores renders as an empty string."""
    # --- act / assert -----------------
    assert str(DistanceStorageTypes(per_store)) == expected


# ==================================================================================================
#  DistanceStorageChoice
# ==================================================================================================
def _declared_spec(metric: DistanceMetric) -> VectorDistanceSpec:
    """Return the declared spec of the distances under `metric`, over the user's vectors as given."""
    return VectorDistanceSpec(matrix_id=0, metric=metric, is_matrix_preprocessed=False)


def test_storage_types_of_follows_the_order_of_the_declared_specs():
    """Each spec gets the storage type of its metric in `per_distance`, or `storage_type` when it is not named."""
    # --- arrange ----------------------
    choice = DistanceStorageChoice(
        DistanceStorageType.FULL_MATRIX_16BIT, per_distance={DistanceMetric.cosine(): DistanceStorageType.LAZY}
    )
    specs = [_declared_spec(DistanceMetric.cosine()), _declared_spec(DistanceMetric.l2_euclidean())]

    # --- act / assert -----------------
    assert choice.storage_types_of(specs) == [DistanceStorageType.LAZY, DistanceStorageType.FULL_MATRIX_16BIT]


@pytest.mark.parametrize(
    "specs, message",
    [
        (
            [_declared_spec(DistanceMetric.l2_euclidean()), _declared_spec(DistanceMetric.cosine())],
            "per_distance names metrics that this solve does not use: L1, axis 1. Its distances are: L2, cosine.",
        ),
        # the distances of a distance-input problem have no metric, so `per_distance` cannot name them
        (
            [FullMatrixDistanceSpec(matrix_id=0, label="user distances")],
            "per_distance names metrics that this solve does not use: L2, L1, axis 1. "
            "Its distances are: user distances.",
        ),
    ],
    ids=["vectors", "distances"],
)
def test_storage_types_of_raises_for_a_metric_that_no_spec_uses(specs: list[DistanceSpec], message: str):
    """The error names the unused metrics and the distances that the solve does have."""
    # --- arrange ----------------------
    metrics = [DistanceMetric.l2_euclidean(), DistanceMetric.l1_manhattan(), DistanceMetric.along_axis(1)]
    choice = DistanceStorageChoice(per_distance=dict.fromkeys(metrics, DistanceStorageType.LAZY))

    # --- act / assert -----------------
    with pytest.raises(ValueError, match=re.escape(message)):
        choice.storage_types_of(specs)
