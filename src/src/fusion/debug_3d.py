import itertools
import math
import sys
from typing import Iterable, Optional

import numpy as np

try:  # Prefer PyQt6, but allow PyQt5 if a machine already has it installed.
    from PyQt6.QtCore import Qt, QTimer, QRectF
    from PyQt6.QtGui import QColor, QBrush, QFont, QPainter, QPen
    from PyQt6.QtWidgets import QApplication, QWidget

    ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
    ALIGN_LEFT = Qt.AlignmentFlag.AlignLeft
    ALIGN_TOP = Qt.AlignmentFlag.AlignTop
    NO_BRUSH = Qt.BrushStyle.NoBrush
    SOLID_LINE = Qt.PenStyle.SolidLine
    DASH_LINE = Qt.PenStyle.DashLine
except ImportError as pyqt6_error:  # pragma: no cover - depends on local GUI package choice.
    try:
        from PyQt5.QtCore import Qt, QTimer, QRectF
        from PyQt5.QtGui import QColor, QBrush, QFont, QPainter, QPen
        from PyQt5.QtWidgets import QApplication, QWidget

        ALIGN_CENTER = Qt.AlignCenter
        ALIGN_LEFT = Qt.AlignLeft
        ALIGN_TOP = Qt.AlignTop
        NO_BRUSH = Qt.NoBrush
        SOLID_LINE = Qt.SolidLine
        DASH_LINE = Qt.DashLine
    except ImportError as pyqt5_error:
        raise ImportError(
            "PyQt display requires PyQt6 or PyQt5. Install the updated requirements.txt "
            "before running main.py, main_live.py, or main_single.py."
        ) from pyqt5_error


SENSOR_COLORS = ["#4488ff", "#00cc88", "#ff8844"]
TRACK_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"]
BACKGROUND_COLOR = "#fbfbfb"
GRID_COLOR = "#e1e1e1"
AXIS_COLOR = "#777777"
ROOM_COLOR = "#888888"
TEXT_COLOR = "#222222"
SINGLE_SENSOR_COLOR = "#888888"


def _xy_distance(a, b):
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))


def _match_tracks(tracks, fused_objects, max_match_distance):
    unmatched_track_ids = set(tracks.keys())
    unmatched_object_indices = set(range(len(fused_objects)))
    assignments = []

    candidate_pairs = []
    for track_id, track in tracks.items():
        for obj_idx, obj in enumerate(fused_objects):
            dist = _xy_distance(track["last_point"], obj)
            if dist <= max_match_distance:
                candidate_pairs.append((dist, track_id, obj_idx))

    candidate_pairs.sort(key=lambda item: item[0])

    for _, track_id, obj_idx in candidate_pairs:
        if track_id in unmatched_track_ids and obj_idx in unmatched_object_indices:
            assignments.append((track_id, obj_idx))
            unmatched_track_ids.remove(track_id)
            unmatched_object_indices.remove(obj_idx)

    return assignments, unmatched_track_ids, unmatched_object_indices


def _finite_points(points: Iterable):
    clean = []
    for point in points or []:
        arr = np.asarray(point, dtype=np.float32)
        if arr.shape[0] >= 2 and np.isfinite(arr).all():
            clean.append(arr)
    return clean


class FusedTrackingWidget(QWidget):
    def __init__(
        self,
        fused_trail_generator,
        interval=80,
        room_half_extent=2.2,
        max_match_distance=0.65,
        show_single_sensor_debug=True,
        persistence_frames=9,
        parent=None,
    ):
        super().__init__(parent)
        self.fused_trail_generator = iter(fused_trail_generator)
        self.frame_cache = []
        self.replay_index = None
        self.room_half_extent = float(room_half_extent)
        self.max_match_distance = float(max_match_distance)
        self.show_single_sensor_debug = bool(show_single_sensor_debug)
        self.persistence_frames = int(persistence_frames)

        self.next_track_id = itertools.count(1)
        self.tracks = {}
        self.frame = None
        self.status_text = "Waiting for live data..."

        self.setWindowTitle("2D Fused Floor Map")
        self.resize(950, 950)
        self.setMinimumSize(640, 640)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance_frame)
        self.timer.start(max(1, int(interval)))

    def _reset_tracks_for_loop(self):
        self.next_track_id = itertools.count(1)
        self.tracks = {}

    def _advance_frame(self):
        if self.replay_index is not None:
            if not self.frame_cache:
                self.status_text = "No frames to display."
                self.update()
                return
            frame = self.frame_cache[self.replay_index]
            if self.replay_index == 0:
                self._reset_tracks_for_loop()
            self.replay_index = (self.replay_index + 1) % len(self.frame_cache)
            self.status_text = "Looping recorded frames."
        else:
            try:
                frame = next(self.fused_trail_generator)
                self.frame_cache.append(frame)
            except StopIteration:
                if not self.frame_cache:
                    self.status_text = "Stream ended with no frames."
                    self.update()
                    return
                self.replay_index = 0
                frame = self.frame_cache[self.replay_index]
                self._reset_tracks_for_loop()
                self.replay_index = (self.replay_index + 1) % len(self.frame_cache)
                self.status_text = "Looping recorded frames."

        self._consume_frame(frame)
        self.update()

    def _consume_frame(self, frame):
        self.frame = frame
        frame_idx = frame.get("frame_idx", 0)
        print(f"[PYQT] Updating frame {frame_idx}")

        fused_objects = _finite_points(frame.get("fused_objects", []))
        assignments, unmatched_track_ids, unmatched_object_indices = _match_tracks(
            self.tracks,
            fused_objects,
            self.max_match_distance,
        )

        for track_id, obj_idx in assignments:
            point = fused_objects[obj_idx]
            self.tracks[track_id]["last_point"] = point
            self.tracks[track_id]["misses"] = 0

        for track_id in unmatched_track_ids:
            self.tracks[track_id]["misses"] += 1

        for obj_idx in unmatched_object_indices:
            point = fused_objects[obj_idx]
            track_id = next(self.next_track_id)
            self.tracks[track_id] = {
                "last_point": point,
                "misses": 0,
                "color": TRACK_COLORS[(track_id - 1) % len(TRACK_COLORS)],
            }

        self.tracks = {
            tid: tr
            for tid, tr in self.tracks.items()
            if tr["misses"] <= self.persistence_frames
        }

    def _plot_rect(self):
        margin_left = 76
        margin_top = 62
        margin_right = 28
        margin_bottom = 72
        return QRectF(
            margin_left,
            margin_top,
            max(1, self.width() - margin_left - margin_right),
            max(1, self.height() - margin_top - margin_bottom),
        )

    def _world_to_pixel(self, x, y):
        rect = self._plot_rect()
        scale = min(rect.width(), rect.height()) / (2.0 * self.room_half_extent)
        cx = rect.left() + rect.width() / 2.0
        cy = rect.top() + rect.height() / 2.0
        return cx + float(x) * scale, cy - float(y) * scale

    def _draw_line_world(self, painter, x1, y1, x2, y2):
        px1, py1 = self._world_to_pixel(x1, y1)
        px2, py2 = self._world_to_pixel(x2, y2)
        painter.drawLine(int(round(px1)), int(round(py1)), int(round(px2)), int(round(py2)))

    def _draw_text_box(self, painter, x, y, text, padding=6):
        metrics = painter.fontMetrics()
        lines = text.split("\n")
        width = max(metrics.horizontalAdvance(line) for line in lines) + padding * 2
        height = metrics.height() * len(lines) + padding * 2
        rect = QRectF(float(x), float(y), float(width), float(height))
        painter.setPen(QPen(QColor("#d5d5d5"), 1))
        painter.setBrush(QBrush(QColor(255, 255, 255, 225)))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.drawText(rect.adjusted(padding, padding, -padding, -padding), ALIGN_LEFT | ALIGN_TOP, text)

    def _draw_point(self, painter, x, y, radius, pen_color, brush_color=None, width=1):
        px, py = self._world_to_pixel(x, y)
        painter.setPen(QPen(QColor(pen_color), width))
        if brush_color is None:
            painter.setBrush(NO_BRUSH)
        else:
            painter.setBrush(QBrush(QColor(brush_color)))
        painter.drawEllipse(QRectF(px - radius, py - radius, radius * 2, radius * 2))
        return px, py

    def _draw_triangle(self, painter, x, y, color):
        px, py = self._world_to_pixel(x, y)
        size = 10
        points = [
            (int(px), int(py - size)),
            (int(px - size), int(py + size)),
            (int(px + size), int(py + size)),
        ]
        from_qpoint = []
        try:
            from PyQt6.QtCore import QPoint
        except ImportError:  # pragma: no cover
            from PyQt5.QtCore import QPoint
        for x0, y0 in points:
            from_qpoint.append(QPoint(x0, y0))
        painter.setPen(QPen(QColor("#222222"), 1))
        painter.setBrush(QBrush(QColor(color)))
        painter.drawPolygon(*from_qpoint)

    def paintEvent(self, event):  # noqa: N802 - Qt naming convention
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing if hasattr(QPainter, "RenderHint") else QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(BACKGROUND_COLOR))
        painter.setFont(QFont("Arial", 10))

        self._draw_base_map(painter)
        if self.frame is None:
            self._draw_waiting(painter)
        else:
            self._draw_frame(painter)

        painter.end()

    def _draw_base_map(self, painter):
        rect = self._plot_rect()
        painter.setPen(QPen(QColor("#cccccc"), 1))
        painter.setBrush(QBrush(QColor("#ffffff")))
        painter.drawRect(rect)

        painter.setPen(QPen(QColor(GRID_COLOR), 1))
        grid_step = 0.5
        start = -math.floor(self.room_half_extent / grid_step) * grid_step
        value = start
        while value <= self.room_half_extent + 1e-6:
            self._draw_line_world(painter, value, -self.room_half_extent, value, self.room_half_extent)
            self._draw_line_world(painter, -self.room_half_extent, value, self.room_half_extent, value)
            value += grid_step

        painter.setPen(QPen(QColor(AXIS_COLOR), 1))
        self._draw_line_world(painter, -self.room_half_extent, 0.0, self.room_half_extent, 0.0)
        self._draw_line_world(painter, 0.0, -self.room_half_extent, 0.0, self.room_half_extent)

        painter.setPen(QPen(QColor(ROOM_COLOR), 1, DASH_LINE))
        room_min = -2.0
        room_max = 2.0
        self._draw_line_world(painter, room_min, room_min, room_max, room_min)
        self._draw_line_world(painter, room_max, room_min, room_max, room_max)
        self._draw_line_world(painter, room_max, room_max, room_min, room_max)
        self._draw_line_world(painter, room_min, room_max, room_min, room_min)

        # Mark the coordinate origin with a small dot, not an X marker.
        px, py = self._world_to_pixel(0.0, 0.0)
        painter.setPen(QPen(QColor("#111111"), 1))
        painter.setBrush(QBrush(QColor("#111111")))
        painter.drawEllipse(QRectF(px - 3, py - 3, 6, 6))
        painter.setBrush(NO_BRUSH)
        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.drawText(int(px + 8), int(py - 8), "origin")

        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.drawText(QRectF(rect.left(), self.height() - 52, rect.width(), 24), ALIGN_CENTER, "X (m)")
        painter.save()
        painter.translate(20, rect.top() + rect.height() / 2.0)
        painter.rotate(-90)
        painter.drawText(QRectF(-80, 0, 160, 24), ALIGN_CENTER, "Y (m)")
        painter.restore()

    def _draw_waiting(self, painter):
        rect = self._plot_rect()
        painter.setFont(QFont("Arial", 16))
        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
        box = QRectF(rect.center().x() - 160, rect.center().y() - 28, 320, 56)
        painter.drawRoundedRect(box, 8, 8)
        painter.drawText(box, ALIGN_CENTER, self.status_text)
        painter.setFont(QFont("Arial", 10))

    def _draw_frame(self, painter):
        frame_idx = self.frame.get("frame_idx", 0)
        view_title = self.frame.get("view_title", "2D Fused Floor Map")
        sensor_centroids = self.frame.get("sensor_centroids", [])
        sensor_positions = np.asarray(self.frame.get("sensor_positions", []), dtype=np.float32)
        sensor_labels = self.frame.get("sensor_labels")
        single_sensor_objects = _finite_points(self.frame.get("single_sensor_objects", []))
        tracked_label = self.frame.get("tracked_object_label", "Confirmed fused objects")

        painter.setFont(QFont("Arial", 14, QFont.Weight.Bold if hasattr(QFont, "Weight") else QFont.Bold))
        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.drawText(QRectF(0, 14, self.width(), 32), ALIGN_CENTER, f"{view_title} - frame {frame_idx}")
        painter.setFont(QFont("Arial", 10))

        for i, sensor_pos in enumerate(sensor_positions):
            if len(sensor_pos) < 2 or not np.isfinite(sensor_pos).all():
                continue
            color = SENSOR_COLORS[i % len(SENSOR_COLORS)]
            sensor_label = sensor_labels[i] if sensor_labels and i < len(sensor_labels) else f"Sensor {i + 1}"
            self._draw_triangle(painter, sensor_pos[0], sensor_pos[1], color)
            px, py = self._world_to_pixel(sensor_pos[0], sensor_pos[1])
            z_text = f"\nz={sensor_pos[2]:.1f}" if len(sensor_pos) > 2 else ""
            self._draw_text_box(painter, px + 14, py - 28, f"{sensor_label}{z_text}", padding=4)

        # Sensor-level cluster centroids are clusters too, so render them as
        # small hollow circles. No X markers are used anywhere in the display.
        for i, centroids in enumerate(sensor_centroids):
            color = SENSOR_COLORS[i % len(SENSOR_COLORS)]
            for centroid in _finite_points(centroids):
                self._draw_point(painter, centroid[0], centroid[1], 6, color, None, width=2)

        if self.show_single_sensor_debug:
            for obj in single_sensor_objects:
                self._draw_point(painter, obj[0], obj[1], 5, SINGLE_SENSOR_COLOR, None, width=1)

        for track_id, track in sorted(self.tracks.items()):
            point = np.asarray(track["last_point"], dtype=np.float32)
            if len(point) < 2 or not np.isfinite(point).all():
                continue
            color = track["color"]
            age_alpha = max(90, 255 - int(track["misses"] * 18))
            qcolor = QColor(color)
            qcolor.setAlpha(age_alpha)
            px, py = self._world_to_pixel(point[0], point[1])
            painter.setPen(QPen(qcolor, 3))
            painter.setBrush(NO_BRUSH)
            painter.drawEllipse(QRectF(px - 11, py - 11, 22, 22))
            z_text = f"\nz={point[2]:.2f}" if len(point) > 2 else ""
            label = f"cluster {track_id}{z_text}"
            self._draw_text_box(painter, px + 14, py - 18, label, padding=4)

        info = f"{tracked_label}: {len(self.tracks)}\nsingle-sensor clusters: {len(single_sensor_objects)}\npersistence: {self.persistence_frames} frames"
        self._draw_text_box(painter, 90, 78, info)
        self._draw_legend(painter)

    def _draw_legend(self, painter):
        rect = self._plot_rect()
        x = max(90, int(rect.right()) - 250)
        y = max(96, int(rect.bottom()) - 112)
        line_h = painter.fontMetrics().height() + 8
        items = [
            ("sensor", SENSOR_COLORS[0], "triangle"),
            ("sensor cluster", SENSOR_COLORS[0], "circle_small"),
            ("single-sensor cluster", SINGLE_SENSOR_COLOR, "circle_small"),
            ("persistent fused cluster", TRACK_COLORS[0], "circle_large"),
        ]

        box = QRectF(x, y, 238, 22 + line_h * len(items))
        painter.setPen(QPen(QColor("#d5d5d5"), 1))
        painter.setBrush(QBrush(QColor(255, 255, 255, 230)))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QPen(QColor(TEXT_COLOR), 1))
        painter.drawText(QRectF(x + 10, y + 6, 218, 18), ALIGN_LEFT | ALIGN_TOP, "Legend")

        try:
            from PyQt6.QtCore import QPoint
        except ImportError:  # pragma: no cover
            from PyQt5.QtCore import QPoint

        for idx, (label, color, shape) in enumerate(items):
            cy = y + 30 + idx * line_h
            sx = x + 18
            if shape == "triangle":
                painter.setPen(QPen(QColor("#222222"), 1))
                painter.setBrush(QBrush(QColor(color)))
                painter.drawPolygon(QPoint(sx + 8, cy - 8), QPoint(sx, cy + 7), QPoint(sx + 16, cy + 7))
            else:
                radius = 8 if shape == "circle_large" else 6
                width = 3 if shape == "circle_large" else 2
                painter.setPen(QPen(QColor(color), width))
                painter.setBrush(NO_BRUSH)
                painter.drawEllipse(QRectF(sx + 8 - radius, cy - radius, radius * 2, radius * 2))
            painter.setPen(QPen(QColor(TEXT_COLOR), 1))
            painter.setBrush(NO_BRUSH)
            painter.drawText(QRectF(x + 46, cy - 10, 180, 22), ALIGN_LEFT | ALIGN_TOP, label)


def animate_fused_tracking(
    fused_trail_generator,
    interval=80,
    room_half_extent=2.2,
    trail_length=80,
    max_match_distance=0.65,
    show_single_sensor_debug=True,
):
    """
    Display the fused floor map in a PyQt window.

    Finite playback loops indefinitely by replaying cached frames from the first frame
    after the source iterator reaches the end.

    This PyQt implementation intentionally does not draw trails.  It keeps the latest
    matched fused point/cluster visible for a short persistence window, then
    removes it after roughly 8-10 missed frames.

    The old trail_length argument is retained for compatibility with existing
    callers.  Values in the 8-10 range are treated as the persistence window;
    larger legacy values keep the new default of 9 frames.
    """
    app = QApplication.instance() or QApplication(sys.argv[:1])
    persistence_frames = int(trail_length) if 8 <= int(trail_length) <= 10 else 9
    widget = FusedTrackingWidget(
        fused_trail_generator=fused_trail_generator,
        interval=interval,
        room_half_extent=room_half_extent,
        max_match_distance=max_match_distance,
        show_single_sensor_debug=show_single_sensor_debug,
        persistence_frames=persistence_frames,
    )
    widget.show()
    app.exec()
    return widget
