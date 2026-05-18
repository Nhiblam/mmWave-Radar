import numpy as np
from fusion.transforms_3d import rotation_z, transform_points_3d, sanitize_points


def test_rotation_identity():
    R = rotation_z(0)
    assert np.allclose(R, np.eye(3))


def test_transform_translation():
    points = np.array([[0, 0, 0]], dtype=np.float32)
    result = transform_points_3d(points, tx=1, ty=2, tz=3, rz_deg=0)

    assert np.allclose(result, np.array([[1, 2, 3]], dtype=np.float32))


def test_transform_rotation_90_deg():
    points = np.array([[1, 0, 0]], dtype=np.float32)
    result = transform_points_3d(points, tx=0, ty=0, tz=0, rz_deg=90)

    assert np.allclose(result[:, :2], np.array([[0, 1]], dtype=np.float32), atol=1e-5)


def test_sanitize_points_empty():
    result = sanitize_points([])
    assert result.shape == (0, 3)