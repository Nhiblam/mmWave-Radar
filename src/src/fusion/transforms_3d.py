import numpy as np


def sanitize_points(points):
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


def rotation_z(deg):
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def apply_xy_convention(points, xy_convention="xy"):
    """
    Try different sensor-local XY axis conventions.

    These are common possibilities when one codebase interprets the hardware
    point-cloud axes differently than another.
    """
    points = sanitize_points(points)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    x = points[:, 0].copy()
    y = points[:, 1].copy()
    z = points[:, 2].copy()

    out = np.empty_like(points)

    if xy_convention == "xy":
        out[:, 0], out[:, 1] = x, y
    elif xy_convention == "y_negx":
        out[:, 0], out[:, 1] = y, -x
    elif xy_convention == "negx_negy":
        out[:, 0], out[:, 1] = -x, -y
    elif xy_convention == "negy_x":
        out[:, 0], out[:, 1] = -y, x
    elif xy_convention == "x_negy":
        out[:, 0], out[:, 1] = x, -y
    elif xy_convention == "negx_y":
        out[:, 0], out[:, 1] = -x, y
    elif xy_convention == "y_x":
        out[:, 0], out[:, 1] = y, x
    elif xy_convention == "negy_negx":
        out[:, 0], out[:, 1] = -y, -x
    else:
        out[:, 0], out[:, 1] = x, y

    out[:, 2] = z
    return sanitize_points(out)


def pose_to_matrix(tx, ty, tz, rz_deg=0.0):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rotation_z(rz_deg)
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return T


def transform_points_3d(points, tx, ty, tz, rx_deg=0, ry_deg=0, rz_deg=0, xy_convention="xy"):
    """
    Sensor frame -> world frame transform using XY convention + yaw + translation.
    """
    points = sanitize_points(points)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    points = apply_xy_convention(points, xy_convention=xy_convention)

    Rz = rotation_z(rz_deg)
    t = np.array([tx, ty, tz], dtype=np.float32)

    world_points = points @ Rz.T + t
    return sanitize_points(world_points)


def apply_pose(points, pose):
    return transform_points_3d(
        points,
        tx=pose["tx"],
        ty=pose["ty"],
        tz=pose["tz"],
        rz_deg=pose.get("rz_deg", 0.0),
        xy_convention=pose.get("xy_convention", "xy"),
    )
