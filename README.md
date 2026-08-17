# 🚦 Traffic Detection & Counting

Camera/video → YOLO detection → multi-object tracking → line-crossing vehicle counting, wrapped in a small API so it can be deployed rather than just run as a script.

Built as a focused Computer Vision portfolio project — a deliberate counterweight to a CV full of LLM/NLP work.

![demo](docs/demo_screenshot.png)

*(Detection box + track id + confidence, the counting line, and a live IN/OUT panel — see `docs/demo.gif` for the full clip. Rendered from `sample_data/synthetic_test.mp4`, included in this repo, so you can reproduce this exact output with one command.)*

## Pipeline

```mermaid
flowchart LR
    A["Video file / webcam\n(cv2.VideoCapture)"] --> B["YOLO detector\n(Ultralytics)"]
    B --> C["ByteTrack tracker\n(persistent IDs)"]
    C --> G["Auto-calibrate line\n(from observed motion)"]
    G --> D["Line-crossing counter\n(custom logic)"]
    D --> E["Annotated video\n+ JSON summary\n(named after the input)"]
    D --> F["FastAPI /count\nendpoint"]
```

Each video gets a counting line placed automatically (orientation + position inferred from how vehicles actually move in the first few seconds of *that* video — see [How the counting logic works](#how-the-counting-logic-works)), and output files are named after the input, so processing a batch of clips never overwrites a previous result.

## Skills demonstrated → where in this repo

| Skill | Where | What it actually does |
|---|---|---|
| **OpenCV** | `src/visualization.py`, `main.py` | Video I/O (`VideoCapture`/`VideoWriter`), drawing boxes/labels/lines, frame-by-frame processing loop |
| **YOLO** | `src/detector_tracker.py` | Loads a pretrained Ultralytics YOLO11 checkpoint, runs inference per frame, filters to vehicle classes |
| **Object Detection** | `src/detector_tracker.py` | Confidence + IoU (NMS) thresholding, class filtering, box decoding |
| **Object Tracking** | `src/detector_tracker.py` (`model.track`) | ByteTrack: Kalman-filter motion prediction + IoU-based data association to keep a stable ID per vehicle across frames — see the docstring in that file for how it actually works, not just how it's called |
| **Object Tracking, applied** | `src/calibration.py` | Track *trajectories* (not just single-frame boxes) are used to auto-detect the dominant direction of motion and place the counting line accordingly — a practical use of tracking output, not just detection |
| **Dataset / annotation** | `dataset/annotation_utils.py`, `dataset/README.md` | YOLO-format label I/O, pixel↔normalized box conversion, annotation visualization, train/val splitting, `data.yaml` generation, and an optional fine-tuning path |
| **Model evaluation** | `evaluate.py` | Precision / recall / mAP50 / mAP50-95 via Ultralytics' `val()`, plus a from-scratch `compute_iou()` so the metric isn't a black box |
| **API / deployment** | `api/app.py`, `Dockerfile` | FastAPI with `/detect` (image) and `/count` (video) endpoints, a minimal test UI, and a container build |

## Project structure

```
traffic-detection-counting/
├── main.py                    # CLI: run detect+track+count on a video, write annotated output
├── evaluate.py                 # Model evaluation (precision/recall/mAP)
├── requirements.txt
├── Dockerfile
├── src/
│   ├── config.py               # Vehicle classes, colors, counting-line config
│   ├── detector_tracker.py     # YOLO detection + ByteTrack tracking wrapper
│   ├── calibration.py          # Auto-detects counting line from observed motion
│   ├── counter.py              # Line-crossing counting logic
│   └── visualization.py        # Drawing: boxes, line, live stats panel
├── api/
│   └── app.py                  # FastAPI app (/detect, /count, /health, demo UI)
├── dataset/
│   ├── README.md                # Annotation format + workflow write-up
│   └── annotation_utils.py     # Format conversion, viz, splitting, data.yaml writer
├── models/                     # yolo11n.pt (auto-downloads if missing)
├── sample_data/                # A test video, so the repo is runnable immediately
└── docs/                       # demo screenshot/gif for this README
```

## Quickstart

```bash
git clone <your-repo-url>
cd traffic-detection-counting
pip install -r requirements.txt

# Run on the included sample video -- no other flags needed
python main.py --source sample_data/synthetic_test.mp4
```

No `--output` and no `--line-orientation`/`--line-position` required:

- **Output naming** defaults to `output/<input filename>_annotated.mp4` and `_summary.json`. Process ten different clips and you get ten separate results — nothing gets overwritten. Re-running the *same* input overwrites only that input's own previous result, which is the expected/idempotent case.
- **Counting line** is auto-calibrated per video: the first 40 frames (`--calibration-frames` to change that) are used to see which way vehicles are actually moving, and the line is placed perpendicular to that motion, positioned where the traffic actually is rather than a fixed guess. Console output says exactly what it picked and why, e.g.:
  ```
  Auto-detected counting line: vertical at 42% (width) -- based on observed motion, 3 track(s) seen in first 40 frames
  ```

This reproduces `output/synthetic_test_summary.json` (a real run, copied from the sandbox this was built and tested in, using the sample video's default auto-calibration):

```json
{
  "total_in": 1,
  "total_out": 0,
  "by_class_in": { "bus": 1 },
  "by_class_out": {},
  "frames_processed": 90,
  "counting_line": { "orientation": "vertical", "position": 0.1 }
}
```

No GPU needed — this ran on CPU only. On a real multi-lane traffic clip you'd naturally see several vehicles and classes counted instead of one. (The hero screenshot/GIF above was generated with an explicit centered line — `--line-orientation vertical --line-position 0.5` — purely for a cleaner illustration; auto-calibration on that same short single-vehicle clip places the line closer to where that one bus happens to be observed, which is correct behavior, just a less centered picture.)

### On your own footage

```bash
python main.py --source path/to/your_video.mp4
```

Want manual control instead? Pass either or both flags to override just that part — anything you don't pass is still auto-detected:

```bash
python main.py --source path/to/your_video.mp4 --line-orientation vertical --line-position 0.5 --conf 0.35
```

Or a live webcam: `--source 0` (auto-calibration works there too — it buffers the first few live frames, then continues the stream normally). See `sample_data/README.md` for where to get a real traffic clip to test with.

## API

```bash
uvicorn api.app:app --reload --port 8000
```

Then open `http://localhost:8000` for a minimal upload UI, or `http://localhost:8000/docs` for interactive Swagger docs. Programmatically:

```bash
# Single image -> JSON detections
curl -X POST http://localhost:8000/detect -F "file=@some_photo.jpg"

# Video -> tracking + counting summary + a link to the annotated output.
# line_orientation/line_position are optional query params -- omit them
# and the line is auto-calibrated per upload, same as the CLI.
curl -X POST "http://localhost:8000/count" -F "file=@some_clip.mp4"

# ...or pin it explicitly:
curl -X POST "http://localhost:8000/count?line_orientation=vertical&line_position=0.5" \
  -F "file=@some_clip.mp4"
```

Every upload gets its own output filename (a run id + the original filename), so concurrent or repeated uploads never collide.

### Docker

```bash
docker build -t traffic-counter .
docker run -p 8000:8000 traffic-counter
```

## Evaluation

```bash
python evaluate.py --data path/to/data.yaml --model models/yolo11n.pt
```

Needs a labeled validation set (`dataset/README.md` covers annotating one and building the `data.yaml`). Reports precision, recall, mAP50, and mAP50-95, overall and per class.

## How the counting logic works

**Placing the line (`src/calibration.py`).** The first N frames are run through detection+tracking before any output is written. For every track seen at least twice, its net displacement (last centroid − first centroid) is measured; summing `|dx|` and `|dy|` across all tracks reveals whether motion is predominantly horizontal or vertical, and the line is placed perpendicular to that axis, at the median position where those tracks were actually observed (clamped to the middle 80% of the frame). Those already-processed calibration frames aren't wasted — they're replayed through the counter/writer afterward instead of being re-run through the detector. If nothing moves in the sample window (empty road, or a source too short to tell), it falls back to a horizontal line at 60% height.

**Counting a crossing (`src/counter.py`).** Each tracked vehicle has a centroid every frame. The counter remembers each track's previous centroid; when it crosses the calibrated (or manually-set) line, that track is counted exactly once — keyed by track ID, so a vehicle sitting near the line for several frames doesn't get double-counted.

## Limitations & possible extensions

- Counting line is axis-aligned (horizontal/vertical). A line at an arbitrary angle would need a cross-product sign test instead of a plain coordinate comparison — noted as a comment in `src/counter.py`.
- Auto-calibration needs to actually *see* motion in the sample window — a clip that opens on an empty road for the first couple of seconds falls back to a fixed default rather than waiting indefinitely. `--calibration-frames` trades off startup delay against how much motion evidence it gets to look at.
- Detection classes and accuracy come from pretrained COCO weights. `dataset/` has the fine-tuning path for adapting to a specific camera/angle.
- No speed estimation — would need either camera calibration (pixels → real-world distance) or a second reference line to time vehicles between two points.
- Single-camera only; no re-identification across multiple cameras.

## License

MIT — use freely for learning, portfolio, or as a base for something bigger.
