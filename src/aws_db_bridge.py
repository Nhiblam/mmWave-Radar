import argparse
import json
import logging
import signal
import ssl
import threading
import time

import paho.mqtt.client as mqtt
from db_store import init_db, insert_raw_frame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_sensor_map = {}
_sensor_map_lock = threading.Lock()
_MAX_NODES = 3
_running = True


def get_or_assign_node_id(serial_no: str):
    with _sensor_map_lock:
        if serial_no in _sensor_map:
            return _sensor_map[serial_no]
        if len(_sensor_map) >= _MAX_NODES:
            logger.warning("Already have %d nodes registered, ignoring serial_no=%s", _MAX_NODES, serial_no)
            return None
        node_id = len(_sensor_map) + 1
        _sensor_map[serial_no] = node_id
        logger.info("Registered new node: serial_no=%s -> node_id=%d", serial_no, node_id)
        return node_id


def _handle_signal(sig, frame):
    global _running
    _running = False


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def make_on_message(db_path: str):
    def on_message(client, userdata, msg):
        logger.info("Message received on topic: %s", msg.topic)

        try:
            raw_text = msg.payload.decode("utf-8", errors="replace")
            logger.info("Raw payload: %s", raw_text[:500])
            payload = json.loads(raw_text)
        except Exception as e:
            logger.error("Failed to parse payload as JSON: %s", e)
            return

        serial_no = payload.get("serial_no")
        timestamp = payload.get("timestamp")
        frame_number = payload.get("radar_frame_number", payload.get("frame_number"))
        point_cloud = payload.get("point_cloud", [])

        if serial_no is None:
            logger.warning("Missing serial_no in payload: %s", payload)
            return
        if timestamp is None:
            logger.warning("Missing timestamp in payload: %s", payload)
            return
        if frame_number is None:
            logger.warning("Missing frame number in payload: %s", payload)
            return
        if not isinstance(point_cloud, list):
            logger.warning("point_cloud is not a list: %s", payload)
            return

        node_id = get_or_assign_node_id(str(serial_no))
        if node_id is None:
            return

        try:
            insert_raw_frame(
                db_path=db_path,
                node_id=node_id,
                timestamp=float(timestamp),
                frame_number=int(frame_number),
                point_cloud=point_cloud,
            )
            logger.info(
                "Inserted frame into DB: node=%d frame=%d points=%d",
                node_id,
                int(frame_number),
                len(point_cloud),
            )
        except Exception as e:
            logger.exception("DB write failed: %s", e)

    return on_message


def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0 or str(reason_code) == "Success":
        logger.info("Connected to AWS IoT Core")
        client.subscribe(userdata["topic"], qos=1)
        logger.info("Subscribed to topic: %s", userdata["topic"])
    else:
        logger.error("Connection failed: %s", reason_code)


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    logger.warning("Disconnected: %s - will auto-reconnect", reason_code)


def main():
    ap = argparse.ArgumentParser(description="AWS IoT -> SQLite bridge")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--topic", default="radar/frames")
    ap.add_argument("--ca", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--client-id", default="ec2-radar-db-bridge")
    ap.add_argument("--db", default="radar.db")
    args = ap.parse_args()

    init_db(args.db)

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
    client.on_message = make_on_message(args.db)

    logger.info("Connecting to %s:8883 ...", args.endpoint)
    client.connect_async(args.endpoint, 8883, keepalive=60)
    client.loop_start()

    while _running:
        time.sleep(0.5)

    logger.info("Shutting down - registered nodes: %s", _sensor_map)
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
