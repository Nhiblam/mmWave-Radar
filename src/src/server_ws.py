import asyncio
import json
import os
import sqlite3
import threading
import time
from queue import Empty, Full, Queue

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from db_store import NODE_IDS, stream_single_node_frames, stream_synced_frames

app = FastAPI()

DB_PATH = os.environ.get("RADAR_DB_PATH", "radar.db")
SYNC_WINDOW = float(os.environ.get("RADAR_SYNC_WINDOW", "0.12"))
HEARTBEAT_INTERVAL = float(os.environ.get("RADAR_HEARTBEAT_INTERVAL", "1.0"))
REPLAY_SPEED = float(os.environ.get("RADAR_REPLAY_SPEED", "1.0"))
STREAM_MODE = os.environ.get("RADAR_STREAM_MODE", "fused").strip().lower()
SINGLE_NODE_ID = int(os.environ.get("RADAR_SINGLE_NODE_ID", "1"))

if STREAM_MODE not in {"fused", "single"}:
    raise ValueError("RADAR_STREAM_MODE must be 'fused' or 'single'")
if SINGLE_NODE_ID not in NODE_IDS:
    raise ValueError(f"RADAR_SINGLE_NODE_ID must be one of {NODE_IDS}")


def _db_total_rows(db_path: str) -> int:
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        cur = conn.cursor()
        total = 0
        for node_id in NODE_IDS:
            cur.execute(f"SELECT COUNT(*) FROM raw_node{node_id}")
            total += cur.fetchone()[0]
        conn.close()
        return total
    except Exception:
        return -1


def make_heartbeat(db_path: str):
    return {
        "type": "heartbeat",
        "ts": time.time(),
        "db_path": db_path,
        "total_rows": _db_total_rows(db_path),
        "stream_mode": STREAM_MODE,
        "single_node_id": SINGLE_NODE_ID if STREAM_MODE == "single" else None,
    }


def _group_to_payload(group):
    frames = []
    for sensor_id, frame in group:
        frames.append(
            {
                "sensor_id": int(sensor_id),
                "timestamp": float(frame["timestamp"]),
                "frame_number": int(frame["frame_number"]),
                "point_cloud": frame["point_cloud"],
            }
        )

    if not frames:
        return None, None, None

    ts_values = [f["timestamp"] for f in frames]
    group_ts = sum(ts_values) / len(ts_values)
    spread_ms = (max(ts_values) - min(ts_values)) * 1000.0 if len(ts_values) > 1 else 0.0

    payload = {
        "type": "frame_group",
        "ts": group_ts,
        "frames": frames,
    }
    return payload, group_ts, spread_ms


def _make_iterator(db_path: str, sync_window: float):
    if STREAM_MODE == "single":
        print(
            f"[server_ws] stream_mode=single node_id={SINGLE_NODE_ID} db={db_path}"
        )
        return stream_single_node_frames(
            db_path=db_path,
            node_id=SINGLE_NODE_ID,
            poll_interval=0.005,
            latest_only=True,
            max_buffer_per_node=512,
        )

    print(f"[server_ws] stream_mode=fused db={db_path} sync_window={sync_window}")
    return stream_synced_frames(
        db_path=db_path,
        poll_interval=0.005,
        sync_tolerance=sync_window,
        latest_only=True,
        max_buffer_per_node=512,
    )


def _producer_thread(db_path: str, sync_window: float, out_queue: Queue, stop_event: threading.Event):
    iterator = _make_iterator(db_path=db_path, sync_window=sync_window)
    expected_group_size = 1 if STREAM_MODE == "single" else len(NODE_IDS)

    while not stop_event.is_set():
        try:
            group = next(iterator)
        except Exception as exc:
            print(f"[server_ws] producer iterator error: {exc}")
            time.sleep(0.01)
            continue

        if not group or len(group) != expected_group_size:
            continue

        try:
            while True:
                out_queue.get_nowait()
        except Empty:
            pass

        try:
            out_queue.put_nowait(group)
        except Full:
            pass


@app.websocket("/ws/frames")
async def ws_frames(websocket: WebSocket):
    await websocket.accept()
    print(
        f"WebSocket client connected. db={DB_PATH} sync_window={SYNC_WINDOW} "
        f"stream_mode={STREAM_MODE} single_node_id={SINGLE_NODE_ID}"
    )

    latest_queue: Queue = Queue(maxsize=1)
    stop_event = threading.Event()
    producer = threading.Thread(
        target=_producer_thread,
        args=(DB_PATH, SYNC_WINDOW, latest_queue, stop_event),
        daemon=True,
    )
    producer.start()

    baseline_wall_time = None
    baseline_group_ts = None
    last_group_ts = None
    send_count = 0
    last_heartbeat = time.time()

    try:
        await websocket.send_text(json.dumps(make_heartbeat(DB_PATH)))

        while True:
            try:
                group = latest_queue.get_nowait()
            except Empty:
                now = time.time()
                if now - last_heartbeat >= HEARTBEAT_INTERVAL:
                    await websocket.send_text(json.dumps(make_heartbeat(DB_PATH)))
                    last_heartbeat = now
                await asyncio.sleep(0.005)
                continue

            payload, group_ts, spread_ms = _group_to_payload(group)
            if payload is None:
                await asyncio.sleep(0.005)
                continue

            now = time.time()

            if last_group_ts is not None and group_ts < last_group_ts:
                baseline_wall_time = now
                baseline_group_ts = group_ts

            if baseline_wall_time is None:
                baseline_wall_time = now
                baseline_group_ts = group_ts

            replay_elapsed = (group_ts - baseline_group_ts) / max(REPLAY_SPEED, 1e-6)
            wall_elapsed = now - baseline_wall_time
            replay_lag_s = wall_elapsed - replay_elapsed

            last_group_ts = group_ts
            send_count += 1

            if send_count % 20 == 0:
                print(
                    f"groups={send_count} "
                    f"frames={len(payload['frames'])} "
                    f"spread_ms={spread_ms:.1f} "
                    f"replay_lag_s={replay_lag_s:.3f} "
                    f"db_rows={_db_total_rows(DB_PATH)}"
                )

            await websocket.send_text(json.dumps(payload))

            now = time.time()
            if now - last_heartbeat >= HEARTBEAT_INTERVAL:
                await websocket.send_text(json.dumps(make_heartbeat(DB_PATH)))
                last_heartbeat = now

            await asyncio.sleep(0)

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as exc:
        print(f"ws_frames fatal error: {exc}")
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        stop_event.set()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8765,
        ws_ping_interval=30,
        ws_ping_timeout=30,
    )
