import numpy as np


def top_down_projection(points_xyz):
    if len(points_xyz) == 0:
        return np.empty((0, 2), dtype=np.float32)

    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    points_xyz = points_xyz[np.isfinite(points_xyz).all(axis=1)]

    # Keep x,y and drop z
    return points_xyz[:, :2]
