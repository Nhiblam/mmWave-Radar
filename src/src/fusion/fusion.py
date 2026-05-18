import numpy as np


def fuse_objects(sensor_centroids, distance_threshold=0.8, min_sensors_to_confirm=2):
    points = []
    for sensor_idx, centroids in enumerate(sensor_centroids):
        for centroid in centroids:
            if centroid is None:
                continue
            centroid = np.asarray(centroid, dtype=np.float32)
            if not np.isfinite(centroid).all():
                continue
            points.append((sensor_idx, centroid))

    if not points:
        return {
            "confirmed_objects": [],
            "single_sensor_objects": [],
            "groups": [],
        }

    fused_groups = []

    for sensor_idx, centroid in points:
        placed = False

        for group in fused_groups:
            used_sensors = {item[0] for item in group}
            group_center = np.mean([item[1] for item in group], axis=0)

            if sensor_idx in used_sensors:
                continue

            if np.linalg.norm(centroid[:2] - group_center[:2]) <= distance_threshold:
                group.append((sensor_idx, centroid))
                placed = True
                break

        if not placed:
            fused_groups.append([(sensor_idx, centroid)])

    confirmed_objects = []
    single_sensor_objects = []

    for group in fused_groups:
        sensors_used = {sensor_idx for sensor_idx, _ in group}
        fused_centroid = np.mean([centroid for _, centroid in group], axis=0)

        if len(sensors_used) >= min_sensors_to_confirm:
            confirmed_objects.append(fused_centroid)
        else:
            single_sensor_objects.append(fused_centroid)

    confirmed_objects.sort(key=lambda c: (c[0] ** 2 + c[1] ** 2, c[2]))
    single_sensor_objects.sort(key=lambda c: (c[0] ** 2 + c[1] ** 2, c[2]))

    return {
        "confirmed_objects": confirmed_objects,
        "single_sensor_objects": single_sensor_objects,
        "groups": fused_groups,
    }
