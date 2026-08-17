from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from src.calibration import auto_calibrate_line, resolve_line_settings
from src.config import PipelineConfig, CountingLineConfig
from src.detector_tracker import VehicleDetectorTracker
from src.counter import LineCounter
from src.visualization import annotate_frame


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Traffic detection, tracking & counting")
    p.add_argument("--source", default="sample_data/synthetic_test.mp4",
                    help="Path to a video file, or an integer webcam index (e.g. 0)")
    p.add_argument("--output", default=None,
                    help="Path to write the annotated video (default: output/<input name>_annotated.mp4)")
    p.add_argument("--summary", default=None,
                    help="Path to write the JSON count summary (default: output/<input name>_summary.json)")
    p.add_argument("--model", default="models/yolo11n.pt", help="Path to a YOLO .pt checkpoint")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--line-orientation", choices=["horizontal", "vertical"], default=None,
                    help="Default: auto-detected from observed motion")
    p.add_argument("--line-position", type=float, default=None,
                    help="Fraction (0-1) of frame height/width. Default: auto-detected from observed motion")
    p.add_argument("--calibration-frames", type=int, default=40,
                    help="How many frames to sample when auto-detecting the counting line")
    p.add_argument("--no-display-progress", action="store_true", help="Suppress per-frame progress prints")
    return p.parse_args()


def resolve_source(source: str):
    try:
        return int(source)  # numeric webcam index, e.g. "0"
    except ValueError:
        return source


def default_output_paths(source: str) -> tuple[str, str]:
    """output/<input stem>_annotated.mp4 + _summary.json, so different inputs never collide."""
    resolved = resolve_source(source)
    stem = f"webcam{resolved}" if isinstance(resolved, int) else Path(source).stem
    return f"output/{stem}_annotated.mp4", f"output/{stem}_summary.json"


def main() -> None:
    args = parse_args()

    default_output, default_summary = default_output_paths(args.source)
    output_path = args.output or default_output
    summary_path = args.summary or default_summary
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(resolve_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base_config = PipelineConfig(model_path=args.model, confidence_threshold=args.conf)
    detector_tracker = VehicleDetectorTracker(base_config)

    # --- Calibrate the counting line unless both orientation and position were given explicitly ---
    if args.line_orientation is not None and args.line_position is not None:
        orientation, position = args.line_orientation, args.line_position
        buffered_frames, buffered_detections = [], []
    else:
        calib = auto_calibrate_line(cap, detector_tracker, sample_frames=args.calibration_frames)
        orientation, position = resolve_line_settings(calib, args.line_orientation, args.line_position)
        buffered_frames, buffered_detections = calib.buffered_frames, calib.buffered_detections
        if not args.no_display_progress:
            basis = "observed motion" if calib.had_motion_signal else "fallback default (no motion detected in sample)"
            print(f"Auto-detected counting line: {orientation} at {position:.0%} "
                  f"({'height' if orientation == 'horizontal' else 'width'}) -- based on {basis}, "
                  f"{calib.tracks_observed} track(s) seen in first {len(buffered_frames)} frames")

    line_config = CountingLineConfig(orientation=orientation, position=position)
    counter = LineCounter(line_config, frame_width=width, frame_height=height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_index = 0
    t_start = time.time()

    def handle_frame(frame, detections):
        nonlocal frame_index
        events = counter.update(detections, frame_index)
        annotated = annotate_frame(frame, detections, counter, frame_index, total_frames)
        writer.write(annotated)
        if events and not args.no_display_progress:
            for e in events:
                print(f"[frame {e.frame_index}] track #{e.track_id} ({e.class_name}) crossed {e.direction}")
        frame_index += 1

    # Replay the frames consumed during calibration -- detections are already computed, no re-inference
    for frame, detections in zip(buffered_frames, buffered_detections):
        handle_frame(frame, detections)

    # Continue with the rest of the stream normally
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detector_tracker.process_frame(frame)
        handle_frame(frame, detections)

    elapsed = time.time() - t_start
    cap.release()
    writer.release()

    summary = counter.summary()
    summary["frames_processed"] = frame_index
    summary["elapsed_seconds"] = round(elapsed, 2)
    summary["avg_fps"] = round(frame_index / elapsed, 2) if elapsed > 0 else None
    summary["source"] = str(args.source)
    summary["output_video"] = output_path
    summary["counting_line"] = {"orientation": orientation, "position": round(position, 3)}

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nAnnotated video written to: {output_path}")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
