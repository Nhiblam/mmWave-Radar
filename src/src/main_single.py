import argparse
import itertools
from pathlib import Path
from typing import Iterable, List, Optional

from parser import RadarFrame, read_jsonl_frames
from main import INITIAL_SENSOR_POSES, world_clusters
from fusion.clustering import compute_centroid
import numpy as np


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
        frame = frames[sensor_idx] if sensor_idx < len(frames) else None
        centroids = []

        if frame is not None:
            _world_points, clusters = world_clusters(frame.points_xyz, sensor_pose)
            for cluster in clusters:
                centroid = compute_centroid(cluster)
                if centroid is not None and np.isfinite(centroid).all():
                    centroids.append(np.asarray(centroid, dtype=np.float32))

        centroids.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2, p[2]))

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


from fusion.debug_3d import animate_fused_tracking
from config_live import (
    ROOM_HALF_EXTENT,
    TRAIL_LENGTH,
    MAX_MATCH_DISTANCE,
    ANIMATION_INTERVAL_MS,
)


TOTAL_SENSORS = len(INITIAL_SENSOR_POSES)
DEFAULT_LOG_DIR = Path("logs/log7_single")


def normalize_angle_name(angle: str) -> str:
    angle = angle.strip()
    if not angle:
        raise ValueError("Angle name cannot be empty")
    return angle if angle.endswith(".jsonl") else f"{angle}.jsonl"


def infer_sensor_id_from_angle(angle_file: str) -> int:
    stem = Path(angle_file).stem
    if not stem.startswith("angle"):
        raise ValueError(f"Could not infer sensor id from {angle_file}")
    return int(stem.replace("angle", ""))


def build_single_sensor_groups(
    frames: Iterable[RadarFrame],
    sensor_id: int,
    loop: bool = False,
) -> Iterable[List[Optional[RadarFrame]]]:
    if not (1 <= sensor_id <= TOTAL_SENSORS):
        raise ValueError(f"sensor_id must be between 1 and {TOTAL_SENSORS}")

    sensor_idx = sensor_id - 1
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("No frames found in selected log file")

    sequence = itertools.cycle(frame_list) if loop else frame_list
    for frame in sequence:
        group = [None] * TOTAL_SENSORS
        group[sensor_idx] = frame
        yield group



def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fully local single-sensor radar viewer (no AWS, no DB, no websocket)."
    )
    ap.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Directory containing angle*.jsonl")
    ap.add_argument(
        "--angle",
        default="angle1",
        help="Angle file to load, e.g. angle1 or angle1.jsonl",
    )
    ap.add_argument(
        "--sensor-id",
        type=int,
        default=None,
        help="Sensor pose to use. Defaults to the number inferred from --angle.",
    )
    ap.add_argument("--interval", type=int, default=ANIMATION_INTERVAL_MS)
    ap.add_argument("--loop", action="store_true", help="Loop the local log forever")
    args = ap.parse_args()

    angle_file = normalize_angle_name(args.angle)
    log_path = Path(args.log_dir) / angle_file
    if not log_path.exists():
        raise SystemExit(f"Missing local log file: {log_path}")

    sensor_id = args.sensor_id or infer_sensor_id_from_angle(angle_file)
    print(f"Running fully local single-sensor view from {log_path} using sensor_id={sensor_id}")

    frames = read_jsonl_frames(str(log_path))
    frame_groups = build_single_sensor_groups(frames, sensor_id=sensor_id, loop=args.loop)
    generator = single_sensor_generator(frame_groups, sensor_id, INITIAL_SENSOR_POSES)

    animate_fused_tracking(
        generator,
        interval=args.interval,
        room_half_extent=ROOM_HALF_EXTENT,
        trail_length=TRAIL_LENGTH,
        max_match_distance=MAX_MATCH_DISTANCE,
        show_single_sensor_debug=False,
    )


if __name__ == "__main__":
    main()
