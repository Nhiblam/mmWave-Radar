import json
import sqlite3
import time
from typing import Dict, List, Optional, Tuple


FrameDict = Dict[str, object]
GroupedFrame = List[Tuple[int, FrameDict]]


NODE_IDS = (1, 2, 3)


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(
        db_path,
        timeout=5.0,
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_db(db_path: str):
    conn = get_connection(db_path)
    cur = conn.cursor()

    for node_id in NODE_IDS:
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS raw_node{node_id} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                frame_number INTEGER NOT NULL,
                point_cloud TEXT NOT NULL
            )
            """
        )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS fused_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            fused_points TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


def insert_raw_frame(db_path: str, node_id: int, timestamp: float, frame_number: int, point_cloud):
    table = f"raw_node{node_id}"
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        f"INSERT INTO {table} (timestamp, frame_number, point_cloud) VALUES (?, ?, ?)",
        (float(timestamp), int(frame_number), json.dumps(point_cloud)),
    )
    conn.commit()
    conn.close()


def _fetch_new_rows(conn: sqlite3.Connection, node_id: int, last_id: int):
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT id, timestamp, frame_number, point_cloud
        FROM raw_node{node_id}
        WHERE id > ?
        ORDER BY id ASC
        """,
        (last_id,),
    )
    return cur.fetchall()


def _decode_points(point_cloud_text: str):
    try:
        pts = json.loads(point_cloud_text)
        return pts if isinstance(pts, list) else []
    except Exception:
        return []


def _append_new_rows(
    conn: sqlite3.Connection,
    buffers: Dict[int, List[FrameDict]],
    last_id: Dict[int, int],
):
    for node_id in NODE_IDS:
        rows = _fetch_new_rows(conn, node_id=node_id, last_id=last_id[node_id])
        for row_id, timestamp, frame_number, point_cloud_text in rows:
            buffers[node_id].append(
                {
                    "timestamp": float(timestamp),
                    "frame_number": int(frame_number),
                    "point_cloud": _decode_points(point_cloud_text),
                }
            )
            last_id[node_id] = row_id


def _trim_buffer_size(buffers: Dict[int, List[FrameDict]], max_buffer_per_node: int):
    for node_id in NODE_IDS:
        if len(buffers[node_id]) > max_buffer_per_node:
            buffers[node_id] = buffers[node_id][-max_buffer_per_node:]


def _pop_oldest_synced_group(
    buffers: Dict[int, List[FrameDict]],
    sync_tolerance: float,
) -> Optional[GroupedFrame]:
    available_nodes = [nid for nid in NODE_IDS if buffers[nid]]
    if len(available_nodes) < len(NODE_IDS):
        return None

    anchor_node = min(available_nodes, key=lambda nid: buffers[nid][0]["timestamp"])
    anchor_ts = float(buffers[anchor_node][0]["timestamp"])

    group: GroupedFrame = []
    used_nodes: List[int] = []

    for node_id in NODE_IDS:
        if not buffers[node_id]:
            return None
        candidate = buffers[node_id][0]
        if abs(float(candidate["timestamp"]) - anchor_ts) <= sync_tolerance:
            group.append((node_id, candidate))
            used_nodes.append(node_id)
        else:
            buffers[anchor_node].pop(0)
            return None

    for node_id in used_nodes:
        buffers[node_id].pop(0)

    return group if len(group) == len(NODE_IDS) else None


def _pop_latest_synced_group(
    buffers: Dict[int, List[FrameDict]],
    sync_tolerance: float,
) -> Optional[GroupedFrame]:
    if not all(buffers[nid] for nid in NODE_IDS):
        return None

    latest_common_ts = min(float(buffers[nid][-1]["timestamp"]) for nid in NODE_IDS)

    chosen: GroupedFrame = []
    chosen_indices: Dict[int, int] = {}

    for node_id in NODE_IDS:
        best_idx = None
        best_abs_dt = None

        for idx in range(len(buffers[node_id]) - 1, -1, -1):
            ts = float(buffers[node_id][idx]["timestamp"])
            dt = abs(ts - latest_common_ts)
            if dt <= sync_tolerance:
                if best_idx is None or dt < best_abs_dt:
                    best_idx = idx
                    best_abs_dt = dt
            if ts < latest_common_ts - sync_tolerance:
                break

        if best_idx is None:
            cutoff = latest_common_ts - sync_tolerance
            while buffers[node_id] and float(buffers[node_id][0]["timestamp"]) < cutoff:
                buffers[node_id].pop(0)
            return None

        chosen_indices[node_id] = best_idx
        chosen.append((node_id, buffers[node_id][best_idx]))

    for node_id in NODE_IDS:
        del buffers[node_id][: chosen_indices[node_id] + 1]

    return chosen


def stream_synced_frames(
    db_path: str,
    poll_interval: float = 0.01,
    sync_tolerance: float = 0.12,
    latest_only: bool = True,
    max_buffer_per_node: int = 512,
):
    """
    Real-time oriented synchronized frame stream.

    latest_only=True:
        Drops stale backlog and yields the freshest complete 3-sensor group.

    latest_only=False:
        Yields oldest complete groups in order.
    """
    conn = get_connection(db_path)
    last_id = {1: 0, 2: 0, 3: 0}
    buffers: Dict[int, List[FrameDict]] = {1: [], 2: [], 3: []}

    try:
        while True:
            _append_new_rows(conn, buffers=buffers, last_id=last_id)
            _trim_buffer_size(buffers, max_buffer_per_node=max_buffer_per_node)

            group = (
                _pop_latest_synced_group(buffers, sync_tolerance=sync_tolerance)
                if latest_only
                else _pop_oldest_synced_group(buffers, sync_tolerance=sync_tolerance)
            )

            if group is not None and len(group) == len(NODE_IDS):
                yield group
                continue

            time.sleep(poll_interval)

    finally:
        conn.close()


def stream_single_node_frames(
    db_path: str,
    node_id: int,
    poll_interval: float = 0.01,
    latest_only: bool = True,
    max_buffer_per_node: int = 512,
):
    """Yield frames for exactly one node as 1-element groups.

    This keeps the websocket payload shape consistent with the fused path:
    each yielded item is still a list of (sensor_id, frame_dict) tuples, but
    only for the requested node.
    """
    if node_id not in NODE_IDS:
        raise ValueError(f"node_id must be one of {NODE_IDS}, got {node_id}")

    conn = get_connection(db_path)
    last_id = {1: 0, 2: 0, 3: 0}
    buffers: Dict[int, List[FrameDict]] = {1: [], 2: [], 3: []}

    try:
        while True:
            _append_new_rows(conn, buffers=buffers, last_id=last_id)
            _trim_buffer_size(buffers, max_buffer_per_node=max_buffer_per_node)

            node_buffer = buffers[node_id]
            if node_buffer:
                frame = node_buffer[-1] if latest_only else node_buffer[0]
                if latest_only:
                    buffers[node_id].clear()
                else:
                    buffers[node_id].pop(0)
                yield [(node_id, frame)]
                continue

            time.sleep(poll_interval)

    finally:
        conn.close()
