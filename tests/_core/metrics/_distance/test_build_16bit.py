import numba
import numpy as np
import pytest
from scipy.spatial.distance import squareform

from max_div._core.metrics import DistanceMetric
from max_div._core.metrics._distance import (
    compute_full_matrix,
    compute_full_matrix_16bit,
    convert_condensed_float32_to_full_uint16,
    convert_full_float32_to_full_uint16,
    decode_distance_from_uint16,
)
from max_div._core.metrics._distance._build import BUILD_BLOCK_WIDTH
from max_div._core.metrics._distance._build_16bit import compute_largest_distance


# ==================================================================================================
#  Built matrices
# ==================================================================================================
@pytest.mark.parametrize("data_scale", [1e-6, 1.0, 1e5])
def test_each_distance_is_within_the_rounding_error_of_the_32_bit_matrix(metric: DistanceMetric, data_scale: float):
    """The 16-bit matrix holds the distances of the 32-bit one to 0.025%, whatever the scale of the vectors."""
    # --- arrange ----------------------
    vectors = ((np.random.default_rng(7).random((30, 3)) + 0.1) * data_scale).astype(np.float32)

    # --- act --------------------------
    data_matrix = compute_full_matrix_16bit(vectors, metric)

    # --- assert -----------------------
    expected = compute_full_matrix(vectors, metric).astype(np.float64)
    # the metrics' own rounding differs by a few units in the last place between the 2 builds
    tolerance = 2.0**-12 + 1e-6
    # below a billionth of the largest distance, the format holds fewer digits
    decoded = np.vectorize(decode_distance_from_uint16)(data_matrix.array, data_matrix.scale)
    np.testing.assert_allclose(decoded, expected, rtol=tolerance, atol=1e-12 * expected.max())
    np.testing.assert_array_equal(data_matrix.array, data_matrix.array.T)


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("n", [30, BUILD_BLOCK_WIDTH, BUILD_BLOCK_WIDTH * 2 + 2])
def test_the_3_builds_give_the_same_matrix(monkeypatch: pytest.MonkeyPatch, n: int, parallel: bool):
    """The builds from vectors, from a full distance matrix and from condensed distances give the same bits."""
    # --- arrange ----------------------
    monkeypatch.setenv("MAXDIV_PARALLEL_BUILD", "1" if parallel else "0")
    # integer coordinates make every sum of squares exact, so no summation order can change a distance
    vectors = np.random.default_rng(3).integers(0, 1000, (n, 4)).astype(np.float32)
    metric = DistanceMetric.l2_euclidean()
    square = compute_full_matrix(vectors, metric)

    # --- act --------------------------
    from_vectors = compute_full_matrix_16bit(vectors, metric)
    from_square = convert_full_float32_to_full_uint16(square)
    from_condensed = convert_condensed_float32_to_full_uint16(squareform(square, checks=False), n)

    # --- assert -----------------------
    for other in (from_square, from_condensed):
        assert other.scale == from_vectors.scale
        np.testing.assert_array_equal(other.array, from_vectors.array)


@pytest.mark.parametrize("n", [30, BUILD_BLOCK_WIDTH * 2 + 2])
def test_the_parallel_build_is_bit_identical(monkeypatch: pytest.MonkeyPatch, metric: DistanceMetric, n: int):
    """The parallel build produces exactly the sequential build's elements and scale."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(7).random((n, 7), dtype=np.float32)

    # --- act --------------------------
    monkeypatch.setenv("MAXDIV_PARALLEL_BUILD", "1")
    parallel = compute_full_matrix_16bit(vectors, metric)
    monkeypatch.setenv("MAXDIV_PARALLEL_BUILD", "0")
    sequential = compute_full_matrix_16bit(vectors, metric)

    # --- assert -----------------------
    assert parallel.scale == sequential.scale
    np.testing.assert_array_equal(parallel.array, sequential.array)


@pytest.mark.parametrize("source", ["vectors", "square", "condensed"])
def test_a_build_completes_a_dirty_buffer(source: str):
    """Each build fills the buffer that it is given, the zero diagonal included, whatever the buffer held before."""
    # --- arrange ----------------------
    vectors = np.random.default_rng(3).random((40, 5), dtype=np.float32)
    metric = DistanceMetric.l2_euclidean()
    square = compute_full_matrix(vectors, metric)
    dirty = np.full((40, 40), 7, dtype=np.uint16)

    # --- act --------------------------
    if source == "vectors":
        data_matrix = compute_full_matrix_16bit(vectors, metric, out=dirty)
    elif source == "square":
        data_matrix = convert_full_float32_to_full_uint16(square, out=dirty)
    else:
        data_matrix = convert_condensed_float32_to_full_uint16(squareform(square, checks=False), 40, out=dirty)

    # --- assert -----------------------
    assert data_matrix.array is dirty
    np.testing.assert_array_equal(np.diag(dirty), np.zeros(40, dtype=np.uint16))
    decoded = np.vectorize(decode_distance_from_uint16)(data_matrix.array, data_matrix.scale)
    np.testing.assert_allclose(decoded, square, rtol=2.0**-12)


def test_only_duplicates_have_a_distance_of_0():
    """Different items keep a distance above 0, also when it is too small for the format."""
    # --- arrange ----------------------
    vectors = np.array([[0.0], [0.0], [1e-9], [1e6]], dtype=np.float32)

    # --- act --------------------------
    data_matrix = compute_full_matrix_16bit(vectors, DistanceMetric.l2_euclidean())

    # --- assert -----------------------
    assert data_matrix.array[0, 1] == 0
    assert data_matrix.array[0, 2] == 1


# ==================================================================================================
#  Invalid distances
# ==================================================================================================
@numba.njit
def _first_coordinate_of_the_second_vector(a: np.ndarray, b: np.ndarray) -> float:
    """Return `b[0]` when `a[0]` is 1, and 1 otherwise, so that the vectors can give 1 pair any distance."""
    if a[0] == 1.0:
        return np.float64(b[0])
    else:
        return 1.0


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("i_invalid", [5, BUILD_BLOCK_WIDTH + 5])
@pytest.mark.parametrize("invalid_distance", [np.inf, np.nan, -0.5])
def test_an_invalid_distance_is_reported_in_place_of_the_largest(
    monkeypatch: pytest.MonkeyPatch, invalid_distance: float, i_invalid: int, parallel: bool
):
    """An infinite, NaN or negative distance is returned, even when every other distance is valid."""
    # --- arrange ----------------------
    monkeypatch.setenv("MAXDIV_PARALLEL_BUILD", "1" if parallel else "0")
    vectors = np.full((i_invalid + 10, 1), 3.0, dtype=np.float32)
    vectors[0] = 1.0  # only item 0 reads the first coordinate of the other item
    vectors[i_invalid] = invalid_distance
    metric = DistanceMetric.custom(_first_coordinate_of_the_second_vector)

    # --- act --------------------------
    reported = compute_largest_distance(vectors, metric)

    # --- assert -----------------------
    np.testing.assert_equal(reported, np.float32(invalid_distance))


@numba.njit
def l1_infinite_above_2(a: np.ndarray, b: np.ndarray) -> float:
    """Return the L1 distance of 2 vectors, and infinity above 2."""
    distance = abs(np.float64(a[0]) - np.float64(b[0]))
    if distance <= 2.0:
        return distance
    else:
        return np.inf


@pytest.mark.parametrize(
    "metric, label, vectors",
    [
        (DistanceMetric.custom(l1_infinite_above_2), "l1_infinite_above_2", [[0.0], [1.0], [5.0]]),
        (DistanceMetric.l2s_euclidean_squared(), "L2²", [[0.0], [1.0], [1e25]]),
    ],
    ids=["custom-function", "overflow"],
)
def test_a_build_raises_on_an_invalid_distance(metric: DistanceMetric, label: str, vectors: list[list[float]]):
    """The error names the metric and the distance, and points to the vectors and to the distance function."""
    # --- act --------------------------
    with pytest.raises(ValueError) as exc_info:
        compute_full_matrix_16bit(np.array(vectors, dtype=np.float32), metric)

    # --- assert -----------------------
    assert str(exc_info.value) == (
        f"Distances must be finite and non-negative, but the metric {label} gives inf for at least 1 pair of items. "
        "Check your vectors for extremely large values, and your distance function if you supplied one."
    )
