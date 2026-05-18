import argparse
import json
import logging
import signal
import ssl
import sys
import time
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import paho.mqtt.client as mqtt


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


RUNNING = True
DEFAULT_SERIAL_MAP = {
    "angle1.jsonl": "aws-test-1",
    "angle2.jsonl": "aws-test-2",
    "angle3.jsonl": "aws-test-3",
}


@dataclass(order=True)
class ReplayItem:
    timestamp: float
    tie_breaker: int
    sensor_name: str
    frame_number: int
    point_cloud: List[List[float]]
    serial_no: str


def _handle_signal(sig, frame):
    del sig, frame
    global RUNNING
    RUNNING = False


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay JSONL radar logs to AWS IoT Core as live MQTT messages."
    )
    parser.add_argument("--endpoint", required=True, help="AWS IoT Core endpoint")
    parser.add_argument("--topic", default="radar/frames", help="MQTT topic")
    parser.add_argument("--ca", default="certs/AmazonRootCA1.pem", help="CA certificate path")
    parser.add_argument("--cert", default="certs/ec2-cert.pem.crt", help="Client certificate path")
    parser.add_argument("--key", default="certs/ec2-private.pem.key", help="Private key path")
    parser.add_argument("--client-id", default="aws-log-replay-publisher", help="MQTT client ID")
    parser.add_argument("--log-dir", default="logs/log7", help="Directory containing one or more angle*.jsonl files")
    parser.add_argument(
        "--angle",
        action="append",
        default=None,
        help=(
            "Only replay this angle file/name. Can be passed multiple times. "
            "Examples: --angle angle1 or --angle angle1.jsonl. "
            "If omitted, all angle*.jsonl files found in --log-dir are replayed."
        ),
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 1.0, 2.0)")
    parser.add_argument("--loop", action="store_true", help="Restart from the beginning after the last frame")
    parser.add_argument("--qos", type=int, choices=(0, 1), default=1, help="MQTT QoS")
    return parser.parse_args()


def normalize_angle_name(angle: str) -> str:
    """Return an angle jsonl filename from either angleN or angleN.jsonl."""
    angle = angle.strip()
    if not angle:
        raise ValueError("Angle name cannot be empty")
    return angle if angle.endswith(".jsonl") else f"{angle}.jsonl"


def discover_angle_files(log_dir: Path, requested_angles: Optional[List[str]] = None) -> List[str]:
    """Choose which angle files to replay from a log directory.

    Backwards compatibility:
    - A 3-angle folder like logs/log7 still replays angle1/2/3 by default.
    - A 1-angle folder like logs/log7_single replays only that one file by default.
    - --angle lets you replay one angle from a multi-angle folder.
    """
    if requested_angles:
        angle_files = [normalize_angle_name(angle) for angle in requested_angles]
    else:
        angle_files = sorted(path.name for path in log_dir.glob("angle*.jsonl"))

    if not angle_files:
        raise SystemExit(f"No angle*.jsonl files found in {log_dir}")

    missing = [name for name in angle_files if not (log_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing selected log files in {log_dir}: {', '.join(missing)}")

    return angle_files


def serial_for_angle(angle_file: str) -> str:
    return DEFAULT_SERIAL_MAP.get(angle_file, angle_file.replace(".jsonl", ""))


def validate_args(args: argparse.Namespace) -> None:
    if args.speed <= 0:
        raise SystemExit("--speed must be > 0")

    for attr in ("ca", "cert", "key"):
        path = Path(getattr(args, attr))
        if not path.exists():
            raise SystemExit(f"Missing TLS file: {path}")

    log_dir = Path(args.log_dir)
    if not log_dir.exists() or not log_dir.is_dir():
        raise SystemExit(f"Missing log directory: {log_dir}")

    args.angle_files = discover_angle_files(log_dir, args.angle)


def on_connect(client, userdata, flags, reason_code, properties=None):
    del client, flags, properties
    if reason_code == 0 or str(reason_code) == "Success":
        logger.info("Connected to AWS IoT Core, publishing to topic=%s", userdata["topic"])
    else:
        logger.error("Connection failed: %s", reason_code)


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    del client, userdata, flags, properties
    if RUNNING:
        logger.warning("Disconnected: %s - paho will retry automatically", reason_code)


def create_client(args: argparse.Namespace) -> mqtt.Client:
    userdata = {"topic": args.topic}
    client = mqtt.Client(
        client_id=args.client_id,
        userdata=userdata,
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    )
    client.tls_set(
        ca_certs=args.ca,
        certfile=args.cert,
        keyfile=args.key,
        tls_version=ssl.PROTOCOL_TLSv1_2,
    )
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    return client


def load_sensor_frames(path: Path, serial_no: str) -> List[ReplayItem]:
    items: List[ReplayItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping bad JSON in %s line %d: %s", path, line_no, exc)
                continue

            timestamp = obj.get("timestamp")
            frame_number = obj.get("frame_number", obj.get("radar_frame_number"))
            point_cloud = obj.get("point_cloud", [])

            if timestamp is None or frame_number is None or not isinstance(point_cloud, list):
                logger.warning("Skipping incomplete row in %s line %d", path, line_no)
                continue

            items.append(
                ReplayItem(
                    timestamp=float(timestamp),
                    tie_breaker=line_no,
                    sensor_name=path.name,
                    frame_number=int(frame_number),
                    point_cloud=point_cloud,
                    serial_no=serial_no,
                )
            )

    items.sort(key=lambda item: (item.timestamp, item.frame_number, item.tie_breaker))
    if not items:
        raise ValueError(f"No valid frames found in {path}")
    return items


def iter_merged_frames(log_dir: Path, angle_files: List[str]) -> Iterator[ReplayItem]:
    per_sensor: Dict[str, List[ReplayItem]] = {
        name: load_sensor_frames(log_dir / name, serial_for_angle(name))
        for name in angle_files
    }

    heap: List[Tuple[float, int, str, int]] = []
    for sensor_idx, (sensor_name, frames) in enumerate(per_sensor.items()):
        first = frames[0]
        heappush(heap, (first.timestamp, sensor_idx, sensor_name, 0))

    while heap:
        _, sensor_idx, sensor_name, frame_idx = heappop(heap)
        item = per_sensor[sensor_name][frame_idx]
        yield item

        next_idx = frame_idx + 1
        if next_idx < len(per_sensor[sensor_name]):
            nxt = per_sensor[sensor_name][next_idx]
            heappush(heap, (nxt.timestamp, sensor_idx, sensor_name, next_idx))


def publish_frame(client: mqtt.Client, topic: str, item: ReplayItem, qos: int) -> None:
    payload = {
        "timestamp": item.timestamp,
        "serial_no": item.serial_no,
        "radar_frame_number": item.frame_number,
        "point_cloud": item.point_cloud,
    }

    info = client.publish(topic, json.dumps(payload), qos=qos)
    info.wait_for_publish()
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        logger.warning(
            "Publish error rc=%s sensor=%s frame=%s",
            info.rc,
            item.sensor_name,
            item.frame_number,
        )
    else:
        logger.info(
            "Published sensor=%s serial=%s frame=%d ts=%.3f points=%d",
            item.sensor_name,
            item.serial_no,
            item.frame_number,
            item.timestamp,
            len(item.point_cloud),
        )


def replay_once(client: mqtt.Client, args: argparse.Namespace, cycle_index: int) -> int:
    angle_files = getattr(args, "angle_files", discover_angle_files(Path(args.log_dir), args.angle))
    merged = list(iter_merged_frames(Path(args.log_dir), angle_files))
    if not merged:
        return 0

    first_ts = merged[0].timestamp
    wall_start = time.monotonic()
    published = 0

    logger.info(
        "Starting replay cycle %d with %d merged frames across %d angle file(s) [%s] at %.2fx speed",
        cycle_index,
        len(merged),
        len(angle_files),
        ", ".join(angle_files),
        args.speed,
    )

    for item in merged:
        if not RUNNING:
            break

        replay_offset = (item.timestamp - first_ts) / args.speed
        target_wall_time = wall_start + replay_offset
        sleep_for = target_wall_time - time.monotonic()
        if sleep_for > 0:
            time.sleep(sleep_for)

        publish_frame(client, args.topic, item, args.qos)
        published += 1

    logger.info("Replay cycle %d complete: published %d frames", cycle_index, published)
    return published


def main() -> int:
    args = parse_args()
    validate_args(args)

    client = create_client(args)
    logger.info("Connecting to %s:8883 ...", args.endpoint)
    client.connect_async(args.endpoint, 8883, keepalive=60)
    client.loop_start()

    time.sleep(1.0)

    cycle_index = 1
    total_published = 0
    try:
        while RUNNING:
            published = replay_once(client, args, cycle_index)
            total_published += published

            if not RUNNING or not args.loop:
                break

            cycle_index += 1
            logger.info("Looping back to start of %s", args.log_dir)

    finally:
        logger.info("Shutting down publisher after %d total frames", total_published)
        client.loop_stop()
        client.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
