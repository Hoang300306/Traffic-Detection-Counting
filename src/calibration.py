"""
Auto-calibration of the counting line.

Manually picking --line-orientation / --line-position for every new video
is tedious and, worse, wrong by default half the time (a line tuned for
footage looking down a road doesn't fit footage looking across one). This
module removes that step: it peeks at the first few seconds, watches which
way tracked vehicles actually move, and places the line perpendicular to
that motion, positioned where the traffic actually is.

Method
------
1. Run detection+tracking on the first `sample_frames` frames (buffering
   both the raw frames and their detections so the caller can replay them
   afterward instead of re-running inference).
2. For every track observed at least twice, take its net displacement
   (last centroid - first centroid).
3. Sum |dx| and |dy| across all tracks. Whichever is larger is the
   dominant motion axis -- the line should be perpendicular to it (a
   horizontal line catches vertical motion, a vertical line catches
   horizontal motion).
4. Position the line at the median observed coordinate along that axis
   (not just the frame's midpoint), so it sits where vehicles are actually
   passing through rather than, say, in a strip of empty sky.
5. If no track shows any motion in the sample window (empty road, or too
   short a sample), fall back to a horizontal line at 60% of frame height
   -- a reasonable default for a typical forward-facing traffic camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector_tracker import Detection, VehicleDetectorTracker

FALLBACK_ORIENTATION = "horizontal"
FALLBACK_POSITION = 0.6
MIN_POSITION, MAX_POSITION = 0.1, 0.9  # keep the line comfortably inside frame


@dataclass
class CalibrationResult:
    dominant_orientation: str            # "horizontal" or "vertical" -- recommended, based on motion
    position_for_horizontal: float       # recommended y-fraction, if a horizontal line is used
    position_for_vertical: float         # recommended x-fraction, if a vertical line is used
    had_motion_signal: bool              # False -> nothing moved in the sample; recommendation is a fallback
    tracks_observed: int
    buffered_frames: list = field(default_factory=list)
    buffered_detections: list = field(default_factory=list)


def auto_calibrate_line(
    cap: cv2.VideoCapture,
    detector_tracker: VehicleDetectorTracker,
    sample_frames: int = 40,
) -> CalibrationResult:
    buffered_frames: list[np.ndarray] = []
    buffered_detections: list[list[Detection]] = []
    first_seen: dict[int, tuple[float, float]] = {}
    last_seen: dict[int, tuple[float, float]] = {}
    width = height = None

    for _ in range(sample_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if width is None:
            height, width = frame.shape[:2]
        buffered_frames.append(frame)

        detections = detector_tracker.process_frame(frame)
        buffered_detections.append(detections)

        for det in detections:
            c = det.centroid
            first_seen.setdefault(det.track_id, c)
            last_seen[det.track_id] = c

    if width is None:  # source produced zero frames
        return CalibrationResult(FALLBACK_ORIENTATION, FALLBACK_POSITION, FALLBACK_POSITION,
                                  had_motion_signal=False, tracks_observed=0)

    dx_total = sum(abs(last_seen[t][0] - first_seen[t][0]) for t in first_seen)
    dy_total = sum(abs(last_seen[t][1] - first_seen[t][1]) for t in first_seen)

    all_xs = [c[0] for c in first_seen.values()] + [c[0] for c in last_seen.values()]
    all_ys = [c[1] for c in first_seen.values()] + [c[1] for c in last_seen.values()]

    pos_h = float(np.clip(np.median(all_ys) / height, MIN_POSITION, MAX_POSITION)) if all_ys else FALLBACK_POSITION
    pos_v = float(np.clip(np.median(all_xs) / width, MIN_POSITION, MAX_POSITION)) if all_xs else FALLBACK_POSITION

    if dx_total == 0 and dy_total == 0:
        return CalibrationResult(FALLBACK_ORIENTATION, pos_h, pos_v,
                                  had_motion_signal=False, tracks_observed=len(first_seen),
                                  buffered_frames=buffered_frames, buffered_detections=buffered_detections)

    # dominant motion is horizontal (dx > dy) -> a VERTICAL line is the gate that catches it, and vice versa
    dominant = "vertical" if dx_total >= dy_total else "horizontal"

    return CalibrationResult(dominant, pos_h, pos_v,
                              had_motion_signal=True, tracks_observed=len(first_seen),
                              buffered_frames=buffered_frames, buffered_detections=buffered_detections)


def resolve_line_settings(
    calib: CalibrationResult,
    requested_orientation: str | None,
    requested_position: float | None,
) -> tuple[str, float]:
    """Combine explicit user overrides with the calibration recommendation, field by field."""
    orientation = requested_orientation or calib.dominant_orientation
    if requested_position is not None:
        position = requested_position
    else:
        position = calib.position_for_horizontal if orientation == "horizontal" else calib.position_for_vertical
    return orientation, position
