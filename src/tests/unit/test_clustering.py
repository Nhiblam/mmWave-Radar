import numpy as np
from fusion.clustering import compute_centroid, sanitize_points


def test_centroid_basic():
    cluster = np.array([[1, 2, 3], [3, 4, 5]], dtype=np.float32)
    result = compute_centroid(cluster)

    assert np.allclose(result, np.array([2, 3, 4], dtype=np.float32))


def test_centroid_empty():
    result = compute_centroid([])
    assert result is None


def test_sanitize_points_removes_invalid_rows():
    points = np.array([
        [1, 2, 3],
        [np.nan, 1, 2],
        [4, 5, 6],
    ], dtype=np.float32)

    result = sanitize_points(points)

    assert result.shape == (2, 3)