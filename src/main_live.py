import argparse
import itertools

import numpy as np

from client_stream import sync_websocket_frame_groups
from main import (
    CALIBRATION_FRAMES,
    INITIAL_SENSOR_POSES,
    choose_runtime_poses,
    collect_calibration_frames_from_groups,
    fused_generator,
    world_clusters,
)
from fusion.clustering import compute_centroid
from fusion.debug_3d import animate_fused_tracking
from config_live import (
    DEFAULT_WS_URL,
    ROOM_HALF_EXTENT,
    TRAIL_LENGTH,
    MAX_MATCH_DISTANCE,
    SHOW_SINGLE_SENSOR_DEBUG,
    ANIMATION_INTERVAL_MS,
)


TOTAL_SENSORS = len(INITIAL_SENSOR_POSES)


def normalize_live_group(group, total_sensors: int = TOTAL_SENSORS):
    """
    Convert a variable-length live frame group into a fixed-length sensor slot list.
    Slot 0 = sensor_id 1, slot 1 = sensor_id 2, etc.
    """
    normalized = [None] * total_sensors
    for frame in group:
        sensor_idx = int(frame.sensor_id) - 1
        if 0 <= sensor_idx < total_sensors:
            normalized[sensor_idx] = frame
    return normalized


def build_live_runtime(ws_url: str):
    print(f"[INFO] build_live_runtime(ws_url={ws_url})")
    raw_live_stream = sync_websocket_frame_groups(ws_url)
    normalized_live_stream = (normalize_live_group(group) for group in raw_live_stream)
    print(f"[INFO] Waiting for live frame groups from server stream: {ws_url}")

    # Use early groups only to compute calibration poses.
    # IMPORTANT: Do NOT replay those warmup groups into the viewer.
    print(f"[INFO] Collecting {CALIBRATION_FRAMES} calibration frame(s) per sensor")
    calib_frames_per_sensor, _warmup_groups = collect_calibration_frames_from_groups(
        normalized_live_stream,
        CALIBRATION_FRAMES,
    )
    poses = choose_runtime_poses(calib_frames_per_sensor)
    print("[INFO] Calibration complete; runtime poses selected")

    # After calibration, continue with the freshest live groups only.
    frame_groups = normalized_live_stream
    return poses, frame_groups


def single_sensor_generator(frame_groups, sensor_id: int, poses):
    sensor_idx = sensor_id - 1
    if not (0 <= sensor_idx < len(poses)):
        raise ValueError(f"sensor_id must be between 1 and {len(poses)}")

    sensor_pose = poses[sensor_idx]
    sensor_positions = np.array(
        [[sensor_pose['tx'], sensor_pose['ty'], sensor_pose['tz']]],
        dtype=np.float32,
    )

    for frame_idx, frames in enumerate(frame_groups):
        print(f"[GEN] Frame group #{frame_idx}, frames received: {len(frames)}")
        frame = frames[sensor_idx] if sensor_idx < len(frames) else None
        centroids = []

        if frame is not None:
            _world_points, clusters = world_clusters(frame.points_xyz, sensor_pose)
            for cluster in clusters:
                centroid = compute_centroid(cluster)
                if centroid is not None and np.isfinite(centroid).all():
                    centroids.append(np.asarray(centroid, dtype=np.float32))

        centroids.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2, p[2]))
        print(f"[GEN] Sensor {sensor_id}: frame_present={frame is not None}, centroids={len(centroids)}")

        yield {
            'frame_idx': frame_idx,
            'sensor_centroids': [centroids],
            'fused_objects': centroids,
            'single_sensor_objects': [],
            'sensor_positions': sensor_positions,
            'sensor_labels': [f'Sensor {sensor_id}'],
            'view_title': f'2D Single-Sensor Floor Map - Sensor {sensor_id}',
            'tracked_object_label': 'Single-sensor tracked objects',
            'trail_label': 'Single-sensor object trails',
        }


def main():
    ap = argparse.ArgumentParser(description="Radar live fusion client")
    ap.add_argument("--ws-url", default=DEFAULT_WS_URL)
    ap.add_argument("--interval", type=int, default=ANIMATION_INTERVAL_MS)
    ap.add_argument(
        "--view-mode",
        choices=["fused", "single"],
        default="fused",
        help="Render fused multi-sensor tracking or a single sensor only.",
    )
    ap.add_argument(
        "--sensor-id",
        type=int,
        default=1,
        help="Sensor to display when --view-mode single is selected.",
    )
    args = ap.parse_args()

    print("=" * 50)
    print("[INFO] Starting main_live")
    print(f"[INFO] WS URL: {args.ws_url}")
    print(f"[INFO] View mode: {args.view_mode}")
    print(f"[INFO] Sensor ID: {getattr(args, 'sensor_id', None)}")
    print("=" * 50)

    if args.view_mode == "fused":
        runtime_poses, frame_groups = build_live_runtime(args.ws_url)
        generator = fused_generator(frame_groups, runtime_poses)
        show_single_sensor_debug = SHOW_SINGLE_SENSOR_DEBUG
    else:
        print(f"[INFO] Waiting for live frames from server stream: {args.ws_url}")
        raw_live_stream = sync_websocket_frame_groups(args.ws_url)
        frame_groups = (normalize_live_group(group) for group in raw_live_stream)
        generator = single_sensor_generator(frame_groups, args.sensor_id, INITIAL_SENSOR_POSES)
        show_single_sensor_debug = False

    print("[INFO] Launching viewer window")
    animate_fused_tracking(
        generator,
        interval=args.interval,
        room_half_extent=ROOM_HALF_EXTENT,
        trail_length=TRAIL_LENGTH,
        max_match_distance=MAX_MATCH_DISTANCE,
        show_single_sensor_debug=show_single_sensor_debug,
    )


if __name__ == "__main__":
    main()
