import numpy as np
from fusion.merge import merge_point_clouds


def test_merge_empty_returns_empty():
    result = merge_point_clouds()
    assert result.shape == (0, 3)


def test_merge_single_cloud():
    cloud = np.array([[1, 2, 3]], dtype=np.float32)
    result = merge_point_clouds(cloud)

    assert result.shape == (1, 3)
    assert np.allclose(result, cloud)


def test_merge_multiple_clouds():
    c1 = np.array([[1, 2, 3]], dtype=np.float32)
    c2 = np.array([[4, 5, 6]], dtype=np.float32)

    result = merge_point_clouds(c1, c2)

    assert result.shape == (2, 3)
    assert np.allclose(result, np.vstack([c1, c2]))