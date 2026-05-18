import numpy as np
from sklearn.cluster import DBSCAN


def sanitize_points(points):
    """
    Convert incoming points to a clean Nx3 float32 array and drop invalid rows.
    Uses float64 temporarily so huge values do not overflow during validation.
    """
    if points is None:
        return np.empty((0, 3), dtype=np.float32)

    points = np.asarray(points, dtype=np.float64)

    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    if points.ndim == 1:
        if points.shape[0] != 3:
            return np.empty((0, 3), dtype=np.float32)
        points = points.reshape(1, 3)

    if points.ndim != 2 or points.shape[1] != 3:
        return np.empty((0, 3), dtype=np.float32)

    finite_mask = np.isfinite(points).all(axis=1)
    points = points[finite_mask]

    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    return points.astype(np.float32, copy=False)


def extract_all_clusters(points, eps=0.3, min_samples=6, use_xy_only=True):
    points = sanitize_points(points)

    if len(points) == 0:
        return []

    fit_points = points[:, :2] if use_xy_only else points
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(fit_points)

    clusters = []
    for label in sorted(set(labels)):
        if label == -1:
            continue
        cluster = points[labels == label]
        if len(cluster) > 0:
            clusters.append(cluster)

    return clusters


def extract_largest_cluster(points, eps=0.3, min_samples=6, use_xy_only=True):
    clusters = extract_all_clusters(
        points,
        eps=eps,
        min_samples=min_samples,
        use_xy_only=use_xy_only,
    )
    if not clusters:
        return None
    return max(clusters, key=len)


def compute_centroid(cluster):
    cluster = sanitize_points(cluster)
    if len(cluster) == 0:
        return None
    return np.mean(cluster, axis=0)
