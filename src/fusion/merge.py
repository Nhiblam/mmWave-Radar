import numpy as np


def merge_point_clouds(*clouds):
    valid = [cloud for cloud in clouds if cloud is not None and len(cloud) > 0]
    if not valid:
        return np.empty((0, 3), dtype=np.float32)
    return np.vstack(valid)
