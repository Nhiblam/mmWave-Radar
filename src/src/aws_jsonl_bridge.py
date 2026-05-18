import argparse
import json
import logging
import signal
import ssl
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_sensor_map = {}
_sensor_lock = threading.Lock()
_running = True
_MAX_NODES = 3


def handle_signal(sig, frame):
    global _running
    _running = False


signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)


def get_or_assign_angle(serial_no: str):
    with _sensor_lock:
        if serial_no in _sensor_map:
            return _sensor_map[serial_no]
        if len(_sensor_map) >= _MAX_NODES:
            logger.warning("Ignoring extra sensor serial_no=%s", serial_no)
            return None
        angle_name = f"angle{len(_sensor_map) + 1}"
        _sensor_map[serial_no] = angle_name
        logger.info("Registered serial_no=%s -> %s", serial_no, angle_name)
        return angle_name


def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def make_on_message(output_dir: Path):
    def on_message(client, userdata, msg):
        try:
            payload = json.loads(msg.payload)
        except json.JSONDecodeError as e:
            logger.error("Bad JSON: %s", e)
            return

        serial_no = payload.get("serial_no")
        timestamp = payload.get("timestamp")
        radar_frame_number = payload.get("radar_frame_number")
        point_cloud = payload.get("point_cloud", [])

        if not serial_no or timestamp is None or radar_frame_number is None:
            logger.warning("Skipping incomplete payload: %s", payload)
            return

        angle_name = get_or_assign_angle(serial_no)
        if angle_name is None:
            return

        out = {
            "timestamp": float(timestamp),
            "frame_number": int(radar_frame_number),
            "point_cloud": point_cloud,
        }

        out_path = output_dir / f"{angle_name}.jsonl"
        append_jsonl(out_path, out)
        logger.info("Wrote %s frame=%s points=%d", angle_name, radar_frame_number, len(point_cloud))

    return on_message


def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0 or str(reason_code) == "Success":
        topic = userdata["topic"]
        logger.info("Connected to AWS IoT Core")
        client.subscribe(topic, qos=1)
        logger.info("Subscribed to topic: %s", topic)
    else:
        logger.error("Connection failed: %s", reason_code)


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    logger.warning("Disconnected: %s", reason_code)


def main():
    ap = argparse.ArgumentParser(description="AWS IoT -> JSONL bridge")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--topic", default="radar/frames")
    ap.add_argument("--ca", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--client-id", default="ec2-radar-jsonl-bridge")
    ap.add_argument("--output-dir", default="live_logs")
    args = ap.parse_args()

    userdata = {"topic": args.topic}
    output_dir = Path(args.output_dir)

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
    client.on_message = make_on_message(output_dir)

    logger.info("Connecting to %s:8883 ...", args.endpoint)
    client.connect_async(args.endpoint, 8883, keepalive=60)
    client.loop_start()

    while _running:
        time.sleep(0.5)

    client.loop_stop()
    client.disconnect()
    logger.info("Stopped. Sensor map: %s", _sensor_map)


if __name__ == "__main__":
    main()
