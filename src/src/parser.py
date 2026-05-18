import json
from dataclasses import dataclass
import numpy as np


@dataclass
class RadarFrame:
    timestamp: float
    frame_number: int
    points_xyz: np.ndarray


def read_jsonl_frames(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)
            pts = np.array(obj["point_cloud"], dtype=np.float32)

            yield RadarFrame(
                timestamp=float(obj["timestamp"]),
                frame_number=int(obj["frame_number"]),
                points_xyz=pts
            )
