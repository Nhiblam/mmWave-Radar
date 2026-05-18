import math
from typing import List, Dict, Tuple

import numpy as np

from fusion.clustering import extract_all_clusters, compute_centroid, sanitize_points
from fusion.transforms_3d import apply_pose


XY_CONVENTION_CANDIDATES = [
    "xy",
    "y_negx",
    "negx_negy",
    "negy_x",
    "x_negy",
    "negx_y",
    "y_x",
    "negy_negx",
]


def _normalize_angle_deg(angle_deg: float) -> float:
    while angle_deg <= -180.0:
        angle_deg += 360.0
    while angle_deg > 180.0:
        angle_deg -= 360.0
    return angle_deg


def _sanitize_xy(points_xy):
    if points_xy is None:
        return np.empty((0, 2), dtype=np.float32)

    points_xy = np.asarray(points_xy, dtype=np.float64)

    if points_xy.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    if points_xy.ndim == 1:
        if points_xy.shape[0] != 2:
            return np.empty((0, 2), dtype=np.float32)
        points_xy = points_xy.reshape(1, 2)

    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)

    finite_mask = np.isfinite(points_xy).all(axis=1)
    points_xy = points_xy[finite_mask]

    if len(points_xy) == 0:
        return np.empty((0, 2), dtype=np.float32)

    return points_xy.astype(np.float32, copy=False)


def _filter_sensor_points(points_xyz, raw_sensor_z_min, raw_sensor_z_max, max_sensor_range_m):
    points = sanitize_points(points_xyz)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    z_mask = (points[:, 2] >= raw_sensor_z_min) & (points[:, 2] <= raw_sensor_z_max)
    sensor_range = np.linalg.norm(points.astype(np.float64), axis=1)
    r_mask = sensor_range <= max_sensor_range_m
    return sanitize_points(points[z_mask & r_mask])


def _filter_world_points(world_points, world_z_min, world_z_max, max_world_xy_radius_m):
    points = sanitize_points(world_points)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    z_mask = (points[:, 2] >= world_z_min) & (points[:, 2] <= world_z_max)
    xy_radius = np.linalg.norm(points[:, :2].astype(np.float64), axis=1)
    xy_mask = xy_radius <= max_world_xy_radius_m
    return sanitize_points(points[z_mask & xy_mask])


def _apply_transform_xy(points_xy: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    points_xy = _sanitize_xy(points_xy)
    if len(points_xy) == 0:
        return np.empty((0, 2), dtype=np.float32)
    out = points_xy @ R.T + t
    return _sanitize_xy(out)


def _rigid_from_two_points(src: np.ndarray, dst: np.ndarray):
    src = _sanitize_xy(src)
    dst = _sanitize_xy(dst)

    if len(src) != 2 or len(dst) != 2:
        return None

    s0, s1 = src
    d0, d1 = dst

    vs = s1 - s0
    vd = d1 - d0

    ns = np.linalg.norm(vs)
    nd = np.linalg.norm(vd)
    if ns < 1e-6 or nd < 1e-6:
        return None

    ang_s = math.atan2(vs[1], vs[0])
    ang_d = math.atan2(vd[1], vd[0])
    yaw = ang_d - ang_s

    c = math.cos(yaw)
    s = math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    t = d0 - (s0 @ R.T)
    return R, t, math.degrees(yaw)


def _best_fit_transform_2d(src: np.ndarray, dst: np.ndarray):
    src = _sanitize_xy(src)
    dst = _sanitize_xy(dst)

    if len(src) == 0 or len(dst) == 0 or len(src) != len(dst):
        return np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.0

    src_center = np.mean(src, axis=0)
    dst_center = np.mean(dst, axis=0)

    src_zero = src - src_center
    dst_zero = dst - dst_center

    H = src_zero.T @ dst_zero
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = dst_center - (src_center @ R.T)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return R.astype(np.float32), t.astype(np.float32), yaw


def _nearest_neighbor_pairs(src_xy: np.ndarray, dst_xy: np.ndarray, max_distance: float):
    src_xy = _sanitize_xy(src_xy)
    dst_xy = _sanitize_xy(dst_xy)

    if len(src_xy) == 0 or len(dst_xy) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    candidates = []
    for i, s in enumerate(src_xy):
        distances = np.linalg.norm(dst_xy - s, axis=1)
        j = int(np.argmin(distances))
        d = float(distances[j])
        if d <= max_distance:
            candidates.append((d, i, j))

    candidates.sort(key=lambda item: item[0])

    used_src = set()
    used_dst = set()
    src_pairs = []
    dst_pairs = []

    for _, i, j in candidates:
        if i in used_src or j in used_dst:
            continue
        used_src.add(i)
        used_dst.add(j)
        src_pairs.append(src_xy[i])
        dst_pairs.append(dst_xy[j])

    if not src_pairs:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    return _sanitize_xy(src_pairs), _sanitize_xy(dst_pairs)


def _ransac_rigid_transform_2d(src_xy: np.ndarray, dst_xy: np.ndarray, inlier_threshold: float = 0.18, iterations: int = 200):
    src_xy = _sanitize_xy(src_xy)
    dst_xy = _sanitize_xy(dst_xy)

    if len(src_xy) < 2 or len(dst_xy) < 2 or len(src_xy) != len(dst_xy):
        return np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.0, np.zeros(len(src_xy), dtype=bool)

    rng = np.random.default_rng(42)
    best_inliers = np.zeros(len(src_xy), dtype=bool)
    best_count = 0
    best_error = float("inf")

    for _ in range(iterations):
        sample_idx = rng.choice(len(src_xy), size=2, replace=False)
        result = _rigid_from_two_points(src_xy[sample_idx], dst_xy[sample_idx])
        if result is None:
            continue

        R, t, _ = result
        transformed = _apply_transform_xy(src_xy, R, t)
        if len(transformed) != len(dst_xy):
            continue

        errors = np.linalg.norm(dst_xy - transformed, axis=1)
        inliers = errors <= inlier_threshold
        count = int(np.sum(inliers))
        mean_error = float(np.mean(errors[inliers])) if count > 0 else float("inf")

        if count > best_count or (count == best_count and mean_error < best_error):
            best_count = count
            best_error = mean_error
            best_inliers = inliers

    if best_count >= 2:
        R, t, yaw = _best_fit_transform_2d(src_xy[best_inliers], dst_xy[best_inliers])
        return R, t, yaw, best_inliers

    R, t, yaw = _best_fit_transform_2d(src_xy, dst_xy)
    return R, t, yaw, np.ones(len(src_xy), dtype=bool)


def _icp_refine_2d(src_xy: np.ndarray, dst_xy: np.ndarray, R_init: np.ndarray, t_init: np.ndarray, max_distance: float = 0.20, iterations: int = 20):
    src_xy = _sanitize_xy(src_xy)
    dst_xy = _sanitize_xy(dst_xy)

    if len(src_xy) == 0 or len(dst_xy) == 0:
        return R_init, t_init, math.degrees(math.atan2(R_init[1, 0], R_init[0, 0]))

    R_total = R_init.copy()
    t_total = t_init.copy()

    for _ in range(iterations):
        transformed = _apply_transform_xy(src_xy, R_total, t_total)
        src_pairs, dst_pairs = _nearest_neighbor_pairs(transformed, dst_xy, max_distance=max_distance)
        if len(src_pairs) < 2:
            break

        R_delta, t_delta, _ = _best_fit_transform_2d(src_pairs, dst_pairs)
        R_total = R_delta @ R_total
        t_total = (t_total @ R_delta.T) + t_delta

    yaw_total = math.degrees(math.atan2(R_total[1, 0], R_total[0, 0]))
    return R_total.astype(np.float32), t_total.astype(np.float32), yaw_total


def _extract_centroid_frames(
    frames,
    pose: Dict,
    eps: float,
    min_samples: int,
    raw_sensor_z_min: float,
    raw_sensor_z_max: float,
    world_z_min: float,
    world_z_max: float,
    max_sensor_range_m: float,
    max_world_xy_radius_m: float,
):
    centroid_frames = []

    for frame in frames:
        sensor_points = _filter_sensor_points(
            frame.points_xyz,
            raw_sensor_z_min=raw_sensor_z_min,
            raw_sensor_z_max=raw_sensor_z_max,
            max_sensor_range_m=max_sensor_range_m,
        )

        if len(sensor_points) == 0:
            centroid_frames.append([])
            continue

        world_points = apply_pose(sensor_points, pose).astype(np.float32)

        world_points = _filter_world_points(
            world_points,
            world_z_min=world_z_min,
            world_z_max=world_z_max,
            max_world_xy_radius_m=max_world_xy_radius_m,
        )

        if len(world_points) == 0:
            centroid_frames.append([])
            continue

        clusters = extract_all_clusters(
            world_points,
            eps=eps,
            min_samples=min_samples,
            use_xy_only=True,
        )
        centroids = [compute_centroid(cluster) for cluster in clusters if cluster is not None and len(cluster) > 0]
        centroids = [c for c in centroids if c is not None and np.isfinite(c).all()]
        centroid_frames.append(centroids)

    return centroid_frames


def _collect_framewise_pairs(ref_centroid_frames, src_centroid_frames, pair_distance: float = 0.85):
    src_pairs_all = []
    dst_pairs_all = []

    for ref_centroids, src_centroids in zip(ref_centroid_frames, src_centroid_frames):
        if not ref_centroids or not src_centroids:
            continue

        ref_xy = _sanitize_xy([c[:2] for c in ref_centroids])
        src_xy = _sanitize_xy([c[:2] for c in src_centroids])

        if len(ref_xy) == 0 or len(src_xy) == 0:
            continue

        src_pairs, dst_pairs = _nearest_neighbor_pairs(src_xy, ref_xy, max_distance=pair_distance)

        if len(src_pairs) >= 1:
            src_pairs_all.append(src_pairs)
            dst_pairs_all.append(dst_pairs)

    if not src_pairs_all:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    return _sanitize_xy(np.vstack(src_pairs_all)), _sanitize_xy(np.vstack(dst_pairs_all))


def _compose_pose_with_delta_xy(pose: Dict, R_delta: np.ndarray, t_delta: np.ndarray, yaw_delta_deg: float):
    t_old = np.array([pose["tx"], pose["ty"]], dtype=np.float32)
    t_new = t_old @ R_delta.T + t_delta
    return {
        **pose,
        "tx": float(t_new[0]),
        "ty": float(t_new[1]),
        "rz_deg": _normalize_angle_deg(float(pose["rz_deg"]) + float(yaw_delta_deg)),
    }


def _recenter_poses_to_triangle_center(poses: List[Dict]) -> Tuple[List[Dict], np.ndarray]:
    xy = np.asarray([[p["tx"], p["ty"]] for p in poses], dtype=np.float32)
    center_xy = np.mean(xy, axis=0)

    recentered = []
    for pose in poses:
        recentered.append(
            {
                **pose,
                "tx": float(pose["tx"] - center_xy[0]),
                "ty": float(pose["ty"] - center_xy[1]),
            }
        )

    world_offset = np.array([center_xy[0], center_xy[1], 0.0], dtype=np.float32)
    return recentered, world_offset


def _score_pose_convention(
    frames,
    pose,
    eps,
    min_samples,
    raw_sensor_z_min,
    raw_sensor_z_max,
    world_z_min,
    world_z_max,
    max_sensor_range_m,
    max_world_xy_radius_m,
):
    centroid_frames = _extract_centroid_frames(
        frames,
        pose,
        eps=eps,
        min_samples=min_samples,
        raw_sensor_z_min=raw_sensor_z_min,
        raw_sensor_z_max=raw_sensor_z_max,
        world_z_min=world_z_min,
        world_z_max=world_z_max,
        max_sensor_range_m=max_sensor_range_m,
        max_world_xy_radius_m=max_world_xy_radius_m,
    )

    all_xy = []
    for centroids in centroid_frames:
        if centroids:
            xy = _sanitize_xy([c[:2] for c in centroids])
            if len(xy) > 0:
                all_xy.append(xy)

    if not all_xy:
        return {
            "count": 0,
            "median_origin_dist": float("inf"),
            "centroid_frames": centroid_frames,
        }

    cloud = _sanitize_xy(np.vstack(all_xy))
    origin_dist = np.linalg.norm(cloud.astype(np.float64), axis=1)
    median_origin_dist = float(np.median(origin_dist)) if len(origin_dist) > 0 else float("inf")

    return {
        "count": int(len(cloud)),
        "median_origin_dist": median_origin_dist,
        "centroid_frames": centroid_frames,
    }


def _search_best_xy_conventions(
    frames_per_sensor,
    initial_poses,
    calibration_frames,
    eps,
    min_samples,
    raw_sensor_z_min,
    raw_sensor_z_max,
    world_z_min,
    world_z_max,
    max_sensor_range_m,
    max_world_xy_radius_m,
):
    usable_frames = min(calibration_frames, *(len(frames) for frames in frames_per_sensor))
    frame_slices = [frames[:usable_frames] for frames in frames_per_sensor]

    chosen_poses = []
    convention_report = []

    for sensor_idx, (frames, pose) in enumerate(zip(frame_slices, initial_poses)):
        best_entry = None

        for convention in XY_CONVENTION_CANDIDATES:
            test_pose = dict(pose)
            test_pose["xy_convention"] = convention

            result = _score_pose_convention(
                frames,
                test_pose,
                eps=eps,
                min_samples=min_samples,
                raw_sensor_z_min=raw_sensor_z_min,
                raw_sensor_z_max=raw_sensor_z_max,
                world_z_min=world_z_min,
                world_z_max=world_z_max,
                max_sensor_range_m=max_sensor_range_m,
                max_world_xy_radius_m=max_world_xy_radius_m,
            )

            entry = {
                "convention": convention,
                "count": result["count"],
                "median_origin_dist": result["median_origin_dist"],
            }

            if best_entry is None:
                best_entry = entry
            else:
                # Prefer more centroid evidence; break ties by smaller distance to origin.
                if entry["count"] > best_entry["count"]:
                    best_entry = entry
                elif entry["count"] == best_entry["count"] and entry["median_origin_dist"] < best_entry["median_origin_dist"]:
                    best_entry = entry

        chosen_pose = dict(pose)
        chosen_pose["xy_convention"] = best_entry["convention"] if best_entry is not None else "xy"
        chosen_poses.append(chosen_pose)

        convention_report.append(
            {
                "sensor": pose.get("name", f"Sensor {sensor_idx + 1}"),
                "xy_convention": chosen_pose["xy_convention"],
                "candidate_point_count": 0 if best_entry is None else best_entry["count"],
                "median_origin_dist": None if best_entry is None else best_entry["median_origin_dist"],
            }
        )

    return chosen_poses, convention_report


def calibrate_sensor_poses(
    frames_per_sensor: List[List],
    initial_poses: List[Dict],
    calibration_frames: int = 120,
    eps: float = 0.34,
    min_samples: int = 4,
    raw_sensor_z_min: float = -2.20,
    raw_sensor_z_max: float = 0.40,
    world_z_min: float = -1.20,
    world_z_max: float = 2.20,
    max_sensor_range_m: float = 6.00,
    max_world_xy_radius_m: float = 3.40,
    auto_xy_convention_search: bool = True,
):
    working_poses = [dict(p) for p in initial_poses]

    convention_report = []
    if auto_xy_convention_search:
        working_poses, convention_report = _search_best_xy_conventions(
            frames_per_sensor,
            working_poses,
            calibration_frames=calibration_frames,
            eps=eps,
            min_samples=min_samples,
            raw_sensor_z_min=raw_sensor_z_min,
            raw_sensor_z_max=raw_sensor_z_max,
            world_z_min=world_z_min,
            world_z_max=world_z_max,
            max_sensor_range_m=max_sensor_range_m,
            max_world_xy_radius_m=max_world_xy_radius_m,
        )

    usable_frames = min(calibration_frames, *(len(frames) for frames in frames_per_sensor))
    frame_slices = [frames[:usable_frames] for frames in frames_per_sensor]

    centroid_sets = [
        _extract_centroid_frames(
            frames,
            pose,
            eps=eps,
            min_samples=min_samples,
            raw_sensor_z_min=raw_sensor_z_min,
            raw_sensor_z_max=raw_sensor_z_max,
            world_z_min=world_z_min,
            world_z_max=world_z_max,
            max_sensor_range_m=max_sensor_range_m,
            max_world_xy_radius_m=max_world_xy_radius_m,
        )
        for frames, pose in zip(frame_slices, working_poses)
    ]

    refined_poses = [dict(working_poses[0])]
    report = {
        "calibration_frames": usable_frames,
        "xy_convention_search": convention_report,
        "sensors": [
            {
                "sensor": working_poses[0].get("name", "Sensor 1"),
                "status": "reference",
                "tx": working_poses[0]["tx"],
                "ty": working_poses[0]["ty"],
                "rz_deg": working_poses[0]["rz_deg"],
                "xy_convention": working_poses[0].get("xy_convention", "xy"),
            }
        ],
    }

    ref_centroid_frames = centroid_sets[0]
    ref_cloud_xy = []
    for centroids in ref_centroid_frames:
        if centroids:
            xy = _sanitize_xy([c[:2] for c in centroids])
            if len(xy) > 0:
                ref_cloud_xy.append(xy)

    ref_cloud_xy = _sanitize_xy(np.vstack(ref_cloud_xy)) if ref_cloud_xy else np.empty((0, 2), dtype=np.float32)

    for sensor_idx in range(1, len(working_poses)):
        src_centroid_frames = centroid_sets[sensor_idx]
        src_pairs, dst_pairs = _collect_framewise_pairs(ref_centroid_frames, src_centroid_frames, pair_distance=0.90)

        if len(src_pairs) < 2:
            refined_poses.append(dict(working_poses[sensor_idx]))
            report["sensors"].append(
                {
                    "sensor": working_poses[sensor_idx].get("name", f"Sensor {sensor_idx + 1}"),
                    "status": "fallback_initial_pose",
                    "matched_pairs": int(len(src_pairs)),
                    "inliers": 0,
                    "residual_xy_m": None,
                    "tx": working_poses[sensor_idx]["tx"],
                    "ty": working_poses[sensor_idx]["ty"],
                    "rz_deg": working_poses[sensor_idx]["rz_deg"],
                    "xy_convention": working_poses[sensor_idx].get("xy_convention", "xy"),
                }
            )
            continue

        R_ransac, t_ransac, _, inliers = _ransac_rigid_transform_2d(
            src_pairs,
            dst_pairs,
            inlier_threshold=0.25,
            iterations=250,
        )

        src_cloud_xy = []
        for centroids in src_centroid_frames:
            if centroids:
                xy = _sanitize_xy([c[:2] for c in centroids])
                if len(xy) > 0:
                    src_cloud_xy.append(xy)

        src_cloud_xy = _sanitize_xy(np.vstack(src_cloud_xy)) if src_cloud_xy else np.empty((0, 2), dtype=np.float32)

        R_refined, t_refined, yaw_refined = _icp_refine_2d(
            src_cloud_xy,
            ref_cloud_xy,
            R_ransac,
            t_ransac,
            max_distance=0.25,
            iterations=20,
        )

        pose_refined = _compose_pose_with_delta_xy(working_poses[sensor_idx], R_refined, t_refined, yaw_refined)
        refined_poses.append(pose_refined)

        if np.any(inliers):
            transformed_inliers = _apply_transform_xy(src_pairs[inliers], R_refined, t_refined)
            residual = float(np.mean(np.linalg.norm(dst_pairs[inliers] - transformed_inliers, axis=1))) if len(transformed_inliers) > 0 else None
        else:
            residual = None

        report["sensors"].append(
            {
                "sensor": working_poses[sensor_idx].get("name", f"Sensor {sensor_idx + 1}"),
                "status": "calibrated",
                "matched_pairs": int(len(src_pairs)),
                "inliers": int(np.sum(inliers)),
                "residual_xy_m": residual,
                "tx": pose_refined["tx"],
                "ty": pose_refined["ty"],
                "rz_deg": pose_refined["rz_deg"],
                "xy_convention": pose_refined.get("xy_convention", "xy"),
            }
        )

    recentered_poses, world_offset = _recenter_poses_to_triangle_center(refined_poses)
    report["world_offset_removed"] = world_offset.tolist()
    report["recentered_poses"] = [
        {
            "sensor": pose.get("name", f"Sensor {idx + 1}"),
            "tx": pose["tx"],
            "ty": pose["ty"],
            "tz": pose["tz"],
            "rz_deg": pose["rz_deg"],
            "xy_convention": pose.get("xy_convention", "xy"),
        }
        for idx, pose in enumerate(recentered_poses)
    ]
    return recentered_poses, report
