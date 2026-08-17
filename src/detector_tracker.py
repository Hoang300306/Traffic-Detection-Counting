from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from .config import PipelineConfig, DEFAULT_CONFIG


@dataclass
class Detection:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixel coords

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class VehicleDetectorTracker:
    """Runs YOLO detection + tracking, filtered down to vehicle classes."""

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG):
        self.config = config
        self.model = YOLO(config.model_path)

    def process_frame(self, frame: np.ndarray) -> list[Detection]:
        """
        Run detection+tracking on a single BGR frame (as read by cv2) and
        return only the tracked vehicle detections.

        `persist=True` tells the tracker this frame continues the same
        video sequence as the previous call, so it keeps track history
        (velocities, missed-frame counts, etc.) instead of resetting.
        """
        results = self.model.track(
            frame,
            persist=True,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            tracker=self.config.tracker,
            classes=list(self.config.vehicle_classes.keys()),
            verbose=False,
        )

        detections: list[Detection] = []
        r = results[0]
        if r.boxes is None or r.boxes.id is None:
            # No tracked boxes this frame (e.g. nothing detected, or the
            # tracker hasn't confirmed a track yet).
            return detections

        boxes = r.boxes.xyxy.cpu().numpy()
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        class_ids = r.boxes.cls.cpu().numpy().astype(int)
        confidences = r.boxes.conf.cpu().numpy()

        for box, tid, cid, conf in zip(boxes, track_ids, class_ids, confidences):
            detections.append(
                Detection(
                    track_id=int(tid),
                    class_id=int(cid),
                    class_name=self.config.vehicle_classes.get(int(cid), str(cid)),
                    confidence=float(conf),
                    xyxy=tuple(box.tolist()),
                )
            )
        return detections

    def reset(self) -> None:
        """Clear tracker state, e.g. before starting a new, unrelated video."""
        if hasattr(self.model.predictor, "trackers"):
            self.model.predictor.trackers[0].reset()
