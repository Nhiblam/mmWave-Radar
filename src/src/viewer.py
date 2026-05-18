import cv2
import numpy as np


class FloorViewer:
    def __init__(self, width=1000, height=1000, scale=120):
        self.width = width
        self.height = height
        self.scale = scale
        self.cx = width // 2
        self.cy = height // 2

    def world_to_pixel(self, x, y):
        px = int(self.cx + float(x) * self.scale)
        py = int(self.cy - float(y) * self.scale)
        return px, py

    def draw_points(self, points_xy, title="Fused Top-Down Map"):
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        cv2.line(canvas, (0, self.cy), (self.width, self.cy), (50, 50, 50), 1)
        cv2.line(canvas, (self.cx, 0), (self.cx, self.height), (50, 50, 50), 1)

        points_xy = np.asarray(points_xy, dtype=np.float32)
        if len(points_xy) > 0:
            points_xy = points_xy[np.isfinite(points_xy).all(axis=1)]

        for x, y in points_xy:
            px, py = self.world_to_pixel(x, y)
            if 0 <= px < self.width and 0 <= py < self.height:
                cv2.circle(canvas, (px, py), 3, (0, 255, 0), -1)

        cv2.imshow("Fused Top-Down Map", canvas)
        return cv2.waitKey(30) & 0xFF
