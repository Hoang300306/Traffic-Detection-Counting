"""
FastAPI deployment layer for the traffic detector.

Endpoints
---------
GET  /                 -> minimal HTML page for manually trying the API
GET  /health           -> liveness check
POST /detect           -> upload a single image, get back JSON detections
POST /count            -> upload a short video, get back a counting summary
                           + a link to download the annotated output video

Run with:
    uvicorn api.app:app --reload --port 8000
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.calibration import auto_calibrate_line, resolve_line_settings  # noqa: E402
from src.config import PipelineConfig, CountingLineConfig  # noqa: E402
from src.counter import LineCounter  # noqa: E402
from src.detector_tracker import VehicleDetectorTracker  # noqa: E402
from src.visualization import annotate_frame  # noqa: E402

APP_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = APP_ROOT / "output" / "api_runs"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Traffic Detection & Counting API",
    description="YOLO-based vehicle detection, tracking, and line-crossing counting.",
    version="1.0.0",
)

_config = PipelineConfig()
_detector_tracker: VehicleDetectorTracker | None = None


def get_detector() -> VehicleDetectorTracker:
    """Lazy-load the model once and reuse it across requests."""
    global _detector_tracker
    if _detector_tracker is None:
        _detector_tracker = VehicleDetectorTracker(_config)
    return _detector_tracker


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": _config.model_path}


@app.post("/detect")
async def detect_image(file: UploadFile = File(...)) -> dict:
    """Run detection (no tracking/counting -- single frame) on an uploaded image."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file")

    run_id = uuid.uuid4().hex[:8]
    img_path = STORAGE_DIR / f"{run_id}_{file.filename}"
    with img_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    frame = cv2.imread(str(img_path))
    if frame is None:
        raise HTTPException(400, "Could not decode image")

    detector = get_detector()
    detector.reset()
    detections = detector.process_frame(frame)

    return {
        "num_vehicles": len(detections),
        "detections": [
            {
                "track_id": d.track_id,
                "class": d.class_name,
                "confidence": round(d.confidence, 3),
                "box_xyxy": [round(v, 1) for v in d.xyxy],
            }
            for d in detections
        ],
    }


@app.post("/count")
async def count_video(
    file: UploadFile = File(...),
    line_orientation: str | None = None,
    line_position: float | None = None,
    calibration_frames: int = 40,
    conf: float = 0.35,
) -> dict:
    """
    Run detection + tracking + line-crossing counting on an uploaded video.

    line_orientation / line_position are optional. Any field left unset is
    auto-detected from the first `calibration_frames` frames of THIS video
    (see src/calibration.py) -- so two uploads with different camera angles
    each get a line that fits them, without the caller having to know the
    angle up front. Every upload also gets its own output filename (a random
    run id + the original filename), so concurrent/repeated uploads never
    overwrite each other's result.
    """
    if not file.filename or not file.filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(400, "Please upload a video file (.mp4, .avi, .mov, .mkv)")

    run_id = uuid.uuid4().hex[:8]
    stem = Path(file.filename).stem
    in_path = STORAGE_DIR / f"{run_id}_input_{file.filename}"
    out_path = STORAGE_DIR / f"{run_id}_{stem}_annotated.mp4"

    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise HTTPException(400, "Could not open uploaded video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    config = PipelineConfig(model_path=_config.model_path, confidence_threshold=conf)
    detector = VehicleDetectorTracker(config)  # fresh tracker state per video

    if line_orientation is not None and line_position is not None:
        orientation, position = line_orientation, line_position
        buffered_frames, buffered_detections = [], []
        calibration_info = None
    else:
        calib = auto_calibrate_line(cap, detector, sample_frames=calibration_frames)
        orientation, position = resolve_line_settings(calib, line_orientation, line_position)
        buffered_frames, buffered_detections = calib.buffered_frames, calib.buffered_detections
        calibration_info = {
            "had_motion_signal": calib.had_motion_signal,
            "tracks_observed": calib.tracks_observed,
            "sampled_frames": len(buffered_frames),
        }

    counter = LineCounter(CountingLineConfig(orientation=orientation, position=position),
                           frame_width=width, frame_height=height)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_index = 0
    for frame, detections in zip(buffered_frames, buffered_detections):
        counter.update(detections, frame_index)
        writer.write(annotate_frame(frame, detections, counter, frame_index, total_frames))
        frame_index += 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detector.process_frame(frame)
        counter.update(detections, frame_index)
        writer.write(annotate_frame(frame, detections, counter, frame_index, total_frames))
        frame_index += 1

    cap.release()
    writer.release()
    in_path.unlink(missing_ok=True)

    summary = counter.summary()
    summary["frames_processed"] = frame_index
    summary["counting_line"] = {"orientation": orientation, "position": round(position, 3)}
    summary["auto_calibration"] = calibration_info
    summary["download_url"] = f"/download/{out_path.name}"
    return summary


@app.get("/download/{filename}")
def download(filename: str) -> FileResponse:
    path = STORAGE_DIR / filename
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.get("/", response_class=HTMLResponse)
def demo_page() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Traffic Detection & Counting API</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 640px; margin: 48px auto; padding: 0 16px; color: #1a1a1a; }
  h1 { font-size: 1.4rem; }
  section { border: 1px solid #ddd; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }
  label { display:block; font-weight: 600; margin-bottom: 6px; font-size: 0.9rem; }
  input[type=file] { margin-bottom: 12px; }
  button { background: #111; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
  pre { background: #f6f6f6; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.85rem; }
  code { background: #f0f0f0; padding: 1px 5px; border-radius: 4px; }
</style>
</head>
<body>
  <h1>🚦 Traffic Detection &amp; Counting API</h1>
  <p>Minimal demo UI. See <code>/docs</code> for the full interactive API reference (Swagger UI).</p>

  <section>
    <label>POST /detect — single image</label>
    <input type="file" id="imgFile" accept="image/*" />
    <button onclick="detectImage()">Run detection</button>
    <pre id="imgResult">—</pre>
  </section>

  <section>
    <label>POST /count — video (detect + track + count)</label>
    <input type="file" id="vidFile" accept="video/*" />
    <button onclick="countVideo()">Run counting</button>
    <pre id="vidResult">—</pre>
  </section>

<script>
async function detectImage() {
  const f = document.getElementById('imgFile').files[0];
  if (!f) return alert('Choose an image first');
  const fd = new FormData(); fd.append('file', f);
  document.getElementById('imgResult').textContent = 'Running...';
  const res = await fetch('/detect', { method: 'POST', body: fd });
  document.getElementById('imgResult').textContent = JSON.stringify(await res.json(), null, 2);
}
async function countVideo() {
  const f = document.getElementById('vidFile').files[0];
  if (!f) return alert('Choose a video first');
  const fd = new FormData(); fd.append('file', f);
  document.getElementById('vidResult').textContent = 'Processing... this can take a while on CPU.';
  const res = await fetch('/count', { method: 'POST', body: fd });
  document.getElementById('vidResult').textContent = JSON.stringify(await res.json(), null, 2);
}
</script>
</body>
</html>
"""
