import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from parser import RadarFrame
from db_store import get_connection, stream_synced_frames


@dataclass
class RawRow:
    node_id: int
    row_id: int
    timestamp: float
    frame_number: int
    point_cloud: list


def frame_to_wire(frame: Optional[RadarFrame]) -> Optional[dict]:
    if frame is None:
        return None
    return {
        "timestamp": float(frame.timestamp),
        "frame_number": int(frame.frame_number),
        "point_cloud": frame.points_xyz.tolist(),
    }


def group_to_wire(group: Tuple[Optional[RadarFrame], Optional[RadarFrame], Optional[RadarFrame]]) -> dict:
    return {
        "type": "frame_group",
        "frames": [frame_to_wire(group[0]), frame_to_wire(group[1]), frame_to_wire(group[2])],
    }


def wire_to_group(payload: dict) -> Tuple[Optional[RadarFrame], Optional[RadarFrame], Optional[RadarFrame]]:
    frames = payload.get("frames", [])
    out: List[Optional[RadarFrame]] = []
    for item in frames[:3]:
        if item is None:
            out.append(None)
            continue
        out.append(
            RadarFrame(
                timestamp=float(item["timestamp"]),
                frame_number=int(item["frame_number"]),
                points_xyz=_points_to_numpy(item.get("point_cloud", [])),
            )
        )
    while len(out) < 3:
        out.append(None)
    return (out[0], out[1], out[2])


def _points_to_numpy(points):
    import numpy as np
    return np.asarray(points, dtype=np.float32)


def latest_counts(db_path: str) -> Dict[str, int]:
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        counts: Dict[str, int] = {}
        for node_id in (1, 2, 3):
            cur.execute(f"SELECT COUNT(*) FROM raw_node{node_id}")
            counts[f"raw_node{node_id}"] = int(cur.fetchone()[0])
        return counts
    finally:
        conn.close()


def latest_rows(db_path: str, limit_per_node: int = 5) -> Dict[str, List[dict]]:
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        result: Dict[str, List[dict]] = {}
        for node_id in (1, 2, 3):
            cur.execute(
                f"""
                SELECT id, timestamp, frame_number, point_cloud
                FROM raw_node{node_id}
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit_per_node,),
            )
            rows = []
            for row_id, timestamp, frame_number, point_cloud_json in cur.fetchall():
                rows.append(
                    {
                        "row_id": int(row_id),
                        "timestamp": float(timestamp),
                        "frame_number": int(frame_number),
                        "point_cloud": json.loads(point_cloud_json),
                    }
                )
            result[f"raw_node{node_id}"] = list(reversed(rows))
        return result
    finally:
        conn.close()


def stream_wire_groups(db_path: str, sync_window: float = 0.15) -> Iterable[dict]:
    for group in stream_synced_frames(db_path=db_path, sync_tolerance=sync_window):
        yield group_to_wire(group)


def make_heartbeat(db_path: str) -> dict:
    return {
        "type": "heartbeat",
        "counts": latest_counts(db_path),
        "ts": time.time(),
    }
