"""Drawing helpers: bounding boxes, track ids, the counting line, and a live stats panel."""

from __future__ import annotations

import cv2
import numpy as np

from .config import CLASS_COLORS
from .counter import LineCounter
from .detector_tracker import Detection

DEFAULT_COLOR = (200, 200, 200)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        color = CLASS_COLORS.get(det.class_id, DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"#{det.track_id} {det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_counting_line(frame: np.ndarray, counter: LineCounter) -> np.ndarray:
    p1, p2 = counter.line_endpoints()
    cv2.line(frame, p1, p2, (0, 220, 255), 2, cv2.LINE_AA)
    return frame


def draw_stats_panel(frame: np.ndarray, counter: LineCounter, frame_index: int, total_frames: int) -> np.ndarray:
    h, w = frame.shape[:2]
    panel_w = 230
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, 130), (30, 30, 30), -1)
    frame[:] = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

    lines = [
        f"Frame {frame_index}/{total_frames}",
        f"IN:  {counter.total_in}",
        f"OUT: {counter.total_out}",
    ]
    y = 22
    for line in lines:
        cv2.putText(frame, line, (w - panel_w + 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22

    y += 4
    for cls_name, count in sorted(counter.counts_in.items()):
        cv2.putText(frame, f"{cls_name}: {count}", (w - panel_w + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1, cv2.LINE_AA)
        y += 18
    return frame


def annotate_frame(frame: np.ndarray, detections: list[Detection], counter: LineCounter,
                    frame_index: int, total_frames: int) -> np.ndarray:
    frame = draw_counting_line(frame, counter)
    frame = draw_detections(frame, detections)
    frame = draw_stats_panel(frame, counter, frame_index, total_frames)
    return frame
