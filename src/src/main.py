import argparse
import itertools
import json
import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from parser import RadarFrame, read_jsonl_frames
from db_store import stream_synced_frames
from fusion.transforms_3d import apply_pose
from fusion.clustering import extract_all_clusters, compute_centroid, sanitize_points
from fusion.fusion import fuse_objects
from fusion.debug_3d import animate_fused_tracking
from fusion.calibration import calibrate_sensor_poses


INITIAL_SENSOR_POSES = [
    {'name': 'Sensor 1', 'tx': 0.0, 'ty': 1.6, 'tz': 1.0, 'rz_deg': -90.0, 'xy_convention': 'xy'},
    {'name': 'Sensor 2', 'tx': -1.3856, 'ty': -0.8, 'tz': 1.0, 'rz_deg': 30.0, 'xy_convention': 'xy'},
    {'name': 'Sensor 3', 'tx': 1.3856, 'ty': -0.8, 'tz': 1.0, 'rz_deg': 150.0, 'xy_convention': 'xy'},
]

LOG_DIR = os.environ.get('LOG_DIR', 'logs/log7')
DB_PATH = os.environ.get('RADAR_DB_PATH', 'radar.db')
LIVE_SOURCE = os.environ.get('LIVE_SOURCE', 'logs')  # logs or db

USE_CALIBRATION = True
AUTO_XY_CONVENTION_SEARCH = True

MIN_MATCHED_PAIRS_FOR_CALIBRATION = 8
MIN_INLIERS_FOR_CALIBRATION = 6
CALIBRATION_FRAMES = 120

CLUSTER_EPS = 0.34
CLUSTER_MIN_SAMPLES = 4
FUSION_DISTANCE_THRESHOLD = 0.85
MIN_SENSORS_TO_CONFIRM = 2

RAW_SENSOR_Z_MIN = -2.20
RAW_SENSOR_Z_MAX = 0.40
WORLD_Z_MIN = -1.20
WORLD_Z_MAX = 2.20
MAX_SENSOR_RANGE_M = 6.00
MAX_WORLD_XY_RADIUS_M = 3.40

PRINT_EVERY_N_FRAMES = 20


FrameGroup = Tuple[Optional[RadarFrame], Optional[RadarFrame], Optional[RadarFrame]]


def load_frame_lists_from_logs(log_dir: str) -> List[List[RadarFrame]]:
    return [
        list(read_jsonl_frames(f'{log_dir}/angle1.jsonl')),
        list(read_jsonl_frames(f'{log_dir}/angle2.jsonl')),
        list(read_jsonl_frames(f'{log_dir}/angle3.jsonl')),
    ]


def iter_frame_groups_from_logs(frame_lists: Sequence[Sequence[RadarFrame]]) -> Iterable[FrameGroup]:
    return zip(*frame_lists)


def collect_calibration_frames_from_groups(frame_groups: Iterable[FrameGroup], target_groups: int) -> Tuple[List[List[RadarFrame]], List[FrameGroup]]:
    warmup_groups: List[FrameGroup] = []
    per_sensor: List[List[RadarFrame]] = [[], [], []]

    for group in itertools.islice(frame_groups, target_groups):
        warmup_groups.append(group)
        for idx, frame in enumerate(group):
            if frame is not None:
                per_sensor[idx].append(frame)

    return per_sensor, warmup_groups


def filter_sensor_frame_points(points_xyz: np.ndarray):
    points = sanitize_points(points_xyz)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    z_mask = (points[:, 2] >= RAW_SENSOR_Z_MIN) & (points[:, 2] <= RAW_SENSOR_Z_MAX)
    sensor_range = np.linalg.norm(points.astype(np.float64), axis=1)
    r_mask = sensor_range <= MAX_SENSOR_RANGE_M

    points = points[z_mask & r_mask]
    return sanitize_points(points)


def filter_world_points(world_points: np.ndarray):
    points = sanitize_points(world_points)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    z_mask = (points[:, 2] >= WORLD_Z_MIN) & (points[:, 2] <= WORLD_Z_MAX)
    xy_radius = np.linalg.norm(points[:, :2].astype(np.float64), axis=1)
    xy_mask = xy_radius <= MAX_WORLD_XY_RADIUS_M

    points = points[z_mask & xy_mask]
    return sanitize_points(points)


def world_clusters(points_xyz: np.ndarray, pose: dict):
    sensor_points = filter_sensor_frame_points(points_xyz)
    if len(sensor_points) == 0:
        return np.empty((0, 3), dtype=np.float32), []

    world_points = apply_pose(sensor_points, pose).astype(np.float32)
    world_points = filter_world_points(world_points)

    if len(world_points) == 0:
        return np.empty((0, 3), dtype=np.float32), []

    clusters = extract_all_clusters(
        world_points,
        eps=CLUSTER_EPS,
        min_samples=CLUSTER_MIN_SAMPLES,
        use_xy_only=True,
    )
    return world_points, clusters


def choose_runtime_poses(frames_per_sensor):
    if not USE_CALIBRATION:
        print('Calibration disabled. Using initial sensor poses.\n')
        return INITIAL_SENSOR_POSES

    calibrated_poses, calibration_report = calibrate_sensor_poses(
        frames_per_sensor,
        INITIAL_SENSOR_POSES,
        calibration_frames=CALIBRATION_FRAMES,
        eps=CLUSTER_EPS,
        min_samples=CLUSTER_MIN_SAMPLES,
        raw_sensor_z_min=RAW_SENSOR_Z_MIN,
        raw_sensor_z_max=RAW_SENSOR_Z_MAX,
        world_z_min=WORLD_Z_MIN,
        world_z_max=WORLD_Z_MAX,
        max_sensor_range_m=MAX_SENSOR_RANGE_M,
        max_world_xy_radius_m=MAX_WORLD_XY_RADIUS_M,
        auto_xy_convention_search=AUTO_XY_CONVENTION_SEARCH,
    )

    print('\n=== Auto Calibration Report ===')
    print(json.dumps(calibration_report, indent=2))
    print('===============================\n')

    non_reference = calibration_report['sensors'][1:]
    weak = False
    for sensor_report in non_reference:
        if sensor_report['status'] != 'calibrated':
            weak = True
            break
        if sensor_report.get('matched_pairs', 0) < MIN_MATCHED_PAIRS_FOR_CALIBRATION:
            weak = True
            break
        if sensor_report.get('inliers', 0) < MIN_INLIERS_FOR_CALIBRATION:
            weak = True
            break

    if weak:
        print('Calibration was weak or failed. Using best-found conventions with initial poses instead.\n')
        fallback = []
        for sensor_report, initial_pose in zip(calibration_report['sensors'], INITIAL_SENSOR_POSES):
            pose = dict(initial_pose)
            if 'xy_convention' in sensor_report:
                pose['xy_convention'] = sensor_report['xy_convention']
            fallback.append(pose)
        return fallback

    print('Calibration accepted.\n')
    return calibrated_poses


def fused_generator(frame_groups: Iterable[FrameGroup], poses):
    sensor_positions = np.array(
        [[p['tx'], p['ty'], p['tz']] for p in poses],
        dtype=np.float32,
    )

    for frame_idx, frames in enumerate(frame_groups):
        raw_world_clouds = []
        sensor_centroids = []
        raw_counts = []
        filtered_counts = []

        for frame, pose in zip(frames, poses):
            raw_counts.append(0 if frame is None or frame.points_xyz is None else len(frame.points_xyz))

            if frame is None:
                raw_world_clouds.append(np.empty((0, 3), dtype=np.float32))
                sensor_centroids.append([])
                filtered_counts.append(0)
                continue

            world_points, clusters = world_clusters(frame.points_xyz, pose)
            raw_world_clouds.append(world_points)
            filtered_counts.append(len(world_points))

            centroids = []
            for cluster in clusters:
                centroid = compute_centroid(cluster)
                if centroid is not None and np.isfinite(centroid).all():
                    centroids.append(centroid)

            sensor_centroids.append(centroids)

        fusion_result = fuse_objects(
            sensor_centroids,
            distance_threshold=FUSION_DISTANCE_THRESHOLD,
            min_sensors_to_confirm=MIN_SENSORS_TO_CONFIRM,
        )

        fused_objects = [np.asarray(p, dtype=np.float32) for p in fusion_result['confirmed_objects']]
        single_sensor_objects = [np.asarray(p, dtype=np.float32) for p in fusion_result['single_sensor_objects']]

        fused_objects.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2, p[2]))
        single_sensor_objects.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2, p[2]))

        if frame_idx % PRINT_EVERY_N_FRAMES == 0:
            print(
                f'frame {frame_idx:03d} | raw={sum(raw_counts):3d} '
                f'filtered={sum(filtered_counts):3d} '
                f'confirmed={len(fused_objects)} single_sensor={len(single_sensor_objects)}'
            )
            for obj_idx, p in enumerate(fused_objects, start=1):
                print(f'  fused obj{obj_idx}: x={p[0]: .3f}, y={p[1]: .3f}, z={p[2]: .3f}')
            for obj_idx, p in enumerate(single_sensor_objects[:5], start=1):
                print(f'  single obj{obj_idx}: x={p[0]: .3f}, y={p[1]: .3f}, z={p[2]: .3f}')

        yield {
            'frame_idx': frame_idx,
            'raw_world_clouds': raw_world_clouds,
            'sensor_centroids': sensor_centroids,
            'fused_objects': fused_objects,
            'single_sensor_objects': single_sensor_objects,
            'sensor_positions': sensor_positions,
        }


def build_runtime(mode: str, log_dir: str, db_path: str, sync_window: float):
    if mode == 'logs':
        frames_per_sensor = load_frame_lists_from_logs(log_dir)
        poses = choose_runtime_poses(frames_per_sensor)
        frame_groups = iter_frame_groups_from_logs(frames_per_sensor)
        return poses, frame_groups

    if mode == 'db':
        db_stream = stream_synced_frames(db_path=db_path, sync_window=sync_window)
        print(f'Waiting for live frames in SQLite DB: {db_path}')
        calib_frames_per_sensor, warmup_groups = collect_calibration_frames_from_groups(db_stream, CALIBRATION_FRAMES)
        poses = choose_runtime_poses(calib_frames_per_sensor)
        frame_groups = itertools.chain(warmup_groups, db_stream)
        return poses, frame_groups

    raise ValueError(f'Unsupported mode: {mode}')


def main():
    ap = argparse.ArgumentParser(description='Radar fusion runner')
    ap.add_argument('--source', choices=['logs', 'db'], default=LIVE_SOURCE)
    ap.add_argument('--log-dir', default=LOG_DIR)
    ap.add_argument('--db', default=DB_PATH)
    ap.add_argument('--sync-window', type=float, default=0.15)
    ap.add_argument('--interval', type=int, default=70)
    args = ap.parse_args()

    runtime_poses, frame_groups = build_runtime(
        mode=args.source,
        log_dir=args.log_dir,
        db_path=args.db,
        sync_window=args.sync_window,
    )

    animate_fused_tracking(
        fused_generator(frame_groups, runtime_poses),
        interval=args.interval,
        room_half_extent=2.2,
        trail_length=9,
        max_match_distance=0.65,
        show_single_sensor_debug=True,
    )


if __name__ == '__main__':
    main()
