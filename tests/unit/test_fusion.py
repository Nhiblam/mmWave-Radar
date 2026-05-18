import numpy as np
from fusion.fusion import fuse_objects


def test_fuse_objects_empty_returns_empty_list():
    result = fuse_objects([[], [], []])
    assert result == []


def test_fuse_objects_single_sensor_returns_same_objects():
    sensor_centroids = [
        [np.array([1.0, 2.0, 0.5], dtype=np.float32)],
        [],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.8)

    assert len(result) == 1
    assert np.allclose(result[0], np.array([1.0, 2.0, 0.5], dtype=np.float32))


def test_fuse_objects_merges_close_points_from_different_sensors():
    sensor_centroids = [
        [np.array([1.0, 1.0, 1.0], dtype=np.float32)],
        [np.array([1.1, 1.0, 1.0], dtype=np.float32)],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.3)

    assert len(result) == 1
    assert np.allclose(result[0], np.array([1.05, 1.0, 1.0], dtype=np.float32))


def test_fuse_objects_does_not_merge_far_points():
    sensor_centroids = [
        [np.array([0.0, 0.0, 1.0], dtype=np.float32)],
        [np.array([2.0, 2.0, 1.0], dtype=np.float32)],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.5)

    assert len(result) == 2