import numpy as np

from fusion.clustering import compute_centroid, extract_all_clusters
from fusion.fusion import fuse_objects
from fusion.project_2d import top_down_projection
from fusion.transforms_3d import apply_pose


def test_two_sensor_cluster_pipeline_confirms_shared_object():
    sensor_a_points = np.array(
        [
            [0.00, 0.00, 0.20],
            [0.03, 0.01, 0.19],
            [-0.02, -0.02, 0.21],
            [4.00, 4.00, 0.00],  # DBSCAN noise
        ],
        dtype=np.float32,
    )
    sensor_b_points = np.array(
        [
            [0.08, 0.02, 0.22],
            [0.10, 0.01, 0.20],
            [0.09, -0.03, 0.21],
        ],
        dtype=np.float32,
    )

    identity_pose = {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rz_deg": 0.0, "xy_convention": "xy"}
    world_a = apply_pose(sensor_a_points, identity_pose)
    world_b = apply_pose(sensor_b_points, identity_pose)

    clusters_a = extract_all_clusters(world_a, eps=0.12, min_samples=3)
    clusters_b = extract_all_clusters(world_b, eps=0.12, min_samples=3)
    centroids = [
        [compute_centroid(cluster) for cluster in clusters_a],
        [compute_centroid(cluster) for cluster in clusters_b],
        [],
    ]

    fused = fuse_objects(centroids, distance_threshold=0.25, min_sensors_to_confirm=2)
    floor_points = top_down_projection(fused["confirmed_objects"])

    assert len(fused["confirmed_objects"]) == 1
    assert floor_points.shape == (1, 2)
    assert np.allclose(floor_points[0], np.array([0.04666667, -0.00166667], dtype=np.float32), atol=1e-4)
