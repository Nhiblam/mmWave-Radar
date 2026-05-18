import numpy as np
from sklearn.cluster import DBSCAN


def cluster_points(points_xyz, eps=0.35, min_samples=4, max_range=10.0):
    if len(points_xyz) == 0:
        return np.empty((0, 3), dtype=np.float32), np.array([], dtype=int)

    points_xyz = np.asarray(points_xyz, dtype=np.float32)

    # Remove NaN / inf
    points_xyz = points_xyz[np.isfinite(points_xyz).all(axis=1)]

    if len(points_xyz) == 0:
        return np.empty((0, 3), dtype=np.float32), np.array([], dtype=int)

    # Remove extreme out-of-range points
    points_xyz = points_xyz[
        (np.abs(points_xyz[:, 0]) < max_range) &
        (np.abs(points_xyz[:, 1]) < max_range)
    ]

    if len(points_xyz) == 0:
        return np.empty((0, 3), dtype=np.float32), np.array([], dtype=int)

    # Cluster using x,y only for floor-level grouping
    xy = points_xyz[:, :2]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(xy)

    keep_mask = labels != -1
    return points_xyz[keep_mask], labels[keep_mask]
