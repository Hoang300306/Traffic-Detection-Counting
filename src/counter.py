"""
Line-crossing counting logic.

The idea: draw one virtual line across the road. Every tracked vehicle has
a centroid position each frame. We remember each track's previous centroid;
when the centroid moves from one side of the line to the other, we count it
exactly once (keyed by track_id so re-detections of the same vehicle don't
inflate the count) and record which direction it crossed in.

This is intentionally simple (axis-aligned line, single-frame-step crossing
test) which keeps it easy to reason about and explain -- the natural next
step, noted in the README, is a generalized line defined by two arbitrary
points using a cross-product sign test so the line can sit at any angle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import CountingLineConfig
from .detector_tracker import Detection


@dataclass
class CrossingEvent:
    track_id: int
    class_name: str
    direction: str  # "in" or "out"
    frame_index: int


class LineCounter:
    def __init__(self, line_config: CountingLineConfig, frame_width: int, frame_height: int):
        self.line_config = line_config
        self.frame_width = frame_width
        self.frame_height = frame_height

        if line_config.orientation == "horizontal":
            self.line_value = line_config.position * frame_height
        elif line_config.orientation == "vertical":
            self.line_value = line_config.position * frame_width
        else:
            raise ValueError("orientation must be 'horizontal' or 'vertical'")

        self._prev_centroid: dict[int, tuple[float, float]] = {}
        self._counted_ids: set[int] = set()

        self.counts_in: dict[str, int] = {}
        self.counts_out: dict[str, int] = {}
        self.events: list[CrossingEvent] = []

    def _axis_value(self, centroid: tuple[float, float]) -> float:
        return centroid[1] if self.line_config.orientation == "horizontal" else centroid[0]

    def update(self, detections: list[Detection], frame_index: int) -> list[CrossingEvent]:
        """Feed one frame's tracked detections in; returns any crossings that happened this frame."""
        new_events: list[CrossingEvent] = []

        seen_ids = set()
        for det in detections:
            seen_ids.add(det.track_id)
            centroid = det.centroid
            prev = self._prev_centroid.get(det.track_id)
            self._prev_centroid[det.track_id] = centroid

            if prev is None or det.track_id in self._counted_ids:
                continue

            prev_val = self._axis_value(prev)
            curr_val = self._axis_value(centroid)

            crossed_forward = prev_val < self.line_value <= curr_val
            crossed_backward = prev_val > self.line_value >= curr_val

            if crossed_forward or crossed_backward:
                direction = "in" if crossed_forward else "out"
                self._counted_ids.add(det.track_id)
                counts = self.counts_in if direction == "in" else self.counts_out
                counts[det.class_name] = counts.get(det.class_name, 0) + 1
                event = CrossingEvent(det.track_id, det.class_name, direction, frame_index)
                self.events.append(event)
                new_events.append(event)

        # Drop centroid memory for tracks that vanished, so ids can be
        # reused/garbage-collected without growing memory unbounded.
        stale_ids = set(self._prev_centroid) - seen_ids
        for tid in stale_ids:
            self._prev_centroid.pop(tid, None)

        return new_events

    @property
    def total_in(self) -> int:
        return sum(self.counts_in.values())

    @property
    def total_out(self) -> int:
        return sum(self.counts_out.values())

    def summary(self) -> dict:
        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "by_class_in": dict(self.counts_in),
            "by_class_out": dict(self.counts_out),
            "num_events": len(self.events),
        }

    def line_endpoints(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Pixel endpoints of the line, for drawing."""
        if self.line_config.orientation == "horizontal":
            y = int(self.line_value)
            return (0, y), (self.frame_width, y)
        else:
            x = int(self.line_value)
            return (x, 0), (x, self.frame_height)
