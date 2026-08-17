"""
Central configuration for the traffic detection & counting pipeline.

Keeping these values in one place makes the project easy to retune for a
different camera angle, road layout, or vehicle mix without touching the
detection/tracking/counting logic itself.
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# COCO class ids for the pretrained YOLO checkpoint that correspond to
# road vehicles. The full COCO dataset has 80 classes; we only care about
# these five for a traffic-counting use case.
# ---------------------------------------------------------------------------
VEHICLE_CLASSES: dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Distinct BGR colors per class, used for drawing boxes/labels with OpenCV.
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    1: (66, 194, 244),   # bicycle - amber
    2: (80, 220, 60),    # car - green
    3: (244, 130, 66),   # motorcycle - blue-ish
    5: (60, 60, 230),    # bus - red
    7: (230, 60, 200),   # truck - magenta
}


@dataclass
class CountingLineConfig:
    """
    Defines a single counting line as a fraction of the frame size, so the
    same config works regardless of the input video's resolution.

    orientation="horizontal" -> line is horizontal at `position` * frame_height
                                 crossing downward counts as "in", upward as "out"
    orientation="vertical"   -> line is vertical at `position` * frame_width
                                 crossing rightward counts as "in", leftward as "out"
    """

    orientation: str = "horizontal"
    position: float = 0.6  # fraction (0-1) of frame height/width
    margin: float = 0.0    # fraction of frame width/height to inset the line from edges


@dataclass
class PipelineConfig:
    model_path: str = "models/yolo11n.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    tracker: str = "bytetrack.yaml"  # ultralytics-provided tracker config
    vehicle_classes: dict[int, str] = field(default_factory=lambda: dict(VEHICLE_CLASSES))
    counting_line: CountingLineConfig = field(default_factory=CountingLineConfig)
    frame_stride: int = 1  # process every Nth frame (1 = every frame)


DEFAULT_CONFIG = PipelineConfig()
