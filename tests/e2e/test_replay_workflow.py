import json

import numpy as np

from parser import read_jsonl_frames
from fusion.clustering import compute_centroid, extract_all_clusters
from fusion.fusion import fuse_objects
from fusion.transforms_3d import apply_pose


def _write_jsonl(path, frames):
    with open(path, "w", encoding="utf-8") as f:
        for frame in frames:
            f.write(json.dumps(frame) + "\n")


def test_jsonl_to_fused_object_workflow(tmp_path):
    frames_a = [
        {
            "timestamp": 1.0,
            "frame_number": 1,
            "point_cloud": [[0.0, 0.0, 0.2], [0.02, 0.0, 0.2], [0.0, 0.02, 0.2]],
        }
    ]
    frames_b = [
        {
            "timestamp": 1.0,
            "frame_number": 1,
            "point_cloud": [[0.08, 0.0, 0.2], [0.10, 0.0, 0.2], [0.08, 0.02, 0.2]],
        }
    ]

    path_a = tmp_path / "angle1.jsonl"
    path_b = tmp_path / "angle2.jsonl"
    _write_jsonl(path_a, frames_a)
    _write_jsonl(path_b, frames_b)

    parsed_a = list(read_jsonl_frames(path_a))
    parsed_b = list(read_jsonl_frames(path_b))
    pose = {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rz_deg": 0.0, "xy_convention": "xy"}

    sensor_centroids = []
    for radar_frame in (parsed_a[0], parsed_b[0]):
        world_points = apply_pose(radar_frame.points_xyz, pose)
        clusters = extract_all_clusters(world_points, eps=0.08, min_samples=3)
        sensor_centroids.append([compute_centroid(cluster) for cluster in clusters])
    sensor_centroids.append([])

    result = fuse_objects(sensor_centroids, distance_threshold=0.2, min_sensors_to_confirm=2)

    assert parsed_a[0].frame_number == 1
    assert parsed_a[0].points_xyz.dtype == np.float32
    assert len(result["confirmed_objects"]) == 1
