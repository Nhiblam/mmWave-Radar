import asyncio
import json
import threading
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Iterable, List

import websockets


@dataclass
class LiveFrame:
    sensor_id: int
    timestamp: float
    frame_number: int
    points_xyz: list

    @property
    def point_cloud(self):
        return self.points_xyz


def _convert_group(item) -> List[LiveFrame]:
    frames = item.get("frames", [])
    group = []
    for frame in frames:
        group.append(
            LiveFrame(
                sensor_id=int(frame["sensor_id"]),
                timestamp=float(frame["timestamp"]),
                frame_number=int(frame["frame_number"]),
                points_xyz=frame["point_cloud"],
            )
        )
    return group


async def _websocket_receiver(ws_url: str, out_queue: Queue, stop_event: threading.Event):
    print(f"[WS] Connecting to {ws_url}")
    async with websockets.connect(
        ws_url,
        max_size=8 * 1024 * 1024,
        ping_interval=30,
        ping_timeout=30,
    ) as websocket:
        print(f"[WS] Connected to {ws_url}")
        async for message in websocket:
            if stop_event.is_set():
                break

            print("[WS] Received message")
            item = json.loads(message)
            msg_type = item.get("type")

            if msg_type == "heartbeat":
                print("[WS] Heartbeat")
                continue
            if msg_type != "frame_group":
                print(f"[WS] Ignoring message type: {msg_type}")
                continue

            group = _convert_group(item)
            if not group:
                print("[WS] Empty frame group")
                continue

            print(f"[WS] Parsed frame group with {len(group)} frame(s)")
            try:
                while True:
                    out_queue.get_nowait()
            except Empty:
                pass

            try:
                out_queue.put_nowait(group)
                print(f"[STREAM] Queued latest frame group with {len(group)} frame(s)")
            except Full:
                print("[STREAM] Queue full, dropped frame group")
                pass


def sync_websocket_frame_groups(ws_url: str) -> Iterable[List[LiveFrame]]:
    """
    Latest-only synchronous generator for the live viewer.
    If frames arrive faster than the client can render, stale frame groups are dropped.
    """
    print(f"[STREAM] Starting sync frame group generator for {ws_url}")
    q: Queue = Queue(maxsize=1)
    stop_event = threading.Event()

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_websocket_receiver(ws_url, q, stop_event))
        finally:
            loop.close()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    try:
        while True:
            try:
                item = q.get(timeout=5.0)
                print(f"[STREAM] Yielding frame group with {len(item)} frame(s)")
                yield item
            except Empty:
                print("[STREAM] Waiting for frame group...")
                # Keep waiting; server heartbeats may be flowing without a frame ready yet.
                continue
    finally:
        stop_event.set()
