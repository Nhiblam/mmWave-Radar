import numpy as np
from fusion.project_2d import top_down_projection


def test_projection_empty():
    result = top_down_projection([])
    assert result.shape == (0, 2)


def test_projection_removes_z():
    points = np.array([[1, 2, 3]], dtype=np.float32)
    result = top_down_projection(points)

    assert result.shape == (1, 2)
    assert np.allclose(result, np.array([[1, 2]], dtype=np.float32))


def test_projection_filters_invalid_rows():
    points = np.array([
        [1, 2, 3],
        [np.nan, 5, 6],
    ], dtype=np.float32)

    result = top_down_projection(points)

    assert result.shape == (1, 2)
    assert np.allclose(result, np.array([[1, 2]], dtype=np.float32))