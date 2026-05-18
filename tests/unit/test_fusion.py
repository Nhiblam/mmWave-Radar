import numpy as np
from fusion.fusion import fuse_objects


def test_fuse_objects_empty_returns_empty_result_dict():
    result = fuse_objects([[], [], []])

    assert result == {
        "confirmed_objects": [],
        "single_sensor_objects": [],
        "groups": [],
    }


def test_fuse_objects_single_sensor_is_debug_only_until_confirmed():
    sensor_centroids = [
        [np.array([1.0, 2.0, 0.5], dtype=np.float32)],
        [],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.8)

    assert result["confirmed_objects"] == []
    assert len(result["single_sensor_objects"]) == 1
    assert np.allclose(result["single_sensor_objects"][0], np.array([1.0, 2.0, 0.5], dtype=np.float32))


def test_fuse_objects_merges_close_points_from_different_sensors():
    sensor_centroids = [
        [np.array([1.0, 1.0, 1.0], dtype=np.float32)],
        [np.array([1.1, 1.0, 1.0], dtype=np.float32)],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.3)

    assert len(result["confirmed_objects"]) == 1
    assert result["single_sensor_objects"] == []
    assert np.allclose(result["confirmed_objects"][0], np.array([1.05, 1.0, 1.0], dtype=np.float32))


def test_fuse_objects_does_not_merge_far_points():
    sensor_centroids = [
        [np.array([0.0, 0.0, 1.0], dtype=np.float32)],
        [np.array([2.0, 2.0, 1.0], dtype=np.float32)],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.5)

    assert result["confirmed_objects"] == []
    assert len(result["single_sensor_objects"]) == 2


def test_fuse_objects_drops_invalid_centroids():
    sensor_centroids = [
        [np.array([np.nan, 0.0, 0.0], dtype=np.float32)],
        [None],
        [np.array([1.0, 2.0, 0.5], dtype=np.float32)],
    ]

    result = fuse_objects(sensor_centroids)

    assert result["confirmed_objects"] == []
    assert len(result["single_sensor_objects"]) == 1
    assert np.allclose(result["single_sensor_objects"][0], np.array([1.0, 2.0, 0.5], dtype=np.float32))


def test_fuse_objects_requires_distinct_sensors_for_confirmation():
    sensor_centroids = [
        [
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            np.array([0.1, 0.0, 1.0], dtype=np.float32),
        ],
        [],
        [],
    ]

    result = fuse_objects(sensor_centroids, distance_threshold=0.5, min_sensors_to_confirm=2)

    assert result["confirmed_objects"] == []
    assert len(result["single_sensor_objects"]) == 2
