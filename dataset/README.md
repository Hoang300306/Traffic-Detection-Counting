# Dataset & annotation workflow

This project detects vehicles with a YOLO model **pretrained on COCO**, which
already includes `car`, `truck`, `bus`, `motorcycle`, and `bicycle` — so no
custom dataset is required to run the pipeline out of the box.

The tooling below is what you'd use to go further: fine-tuning on footage
from your own camera/angle/lighting, which is how you'd improve accuracy on
a specific intersection in a real deployment.

## 1. Annotation format

YOLO expects one `.txt` label file per image, same name as the image:

```
images/train/frame_0001.jpg
labels/train/frame_0001.txt
```

Each line in the `.txt` file is one object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All four numbers are normalized to `0-1` (divide by image width/height).
A frame with no vehicles gets an **empty** `.txt` file (not a missing one).

Example — a car roughly centered, taking up 30% of the frame width and 20% of the height:
```
2 0.51 0.62 0.30 0.20
```

Class ids used in this project (matching COCO's ids, so they line up with
the pretrained model's output):

| id | class |
|----|-------|
| 1  | bicycle |
| 2  | car |
| 3  | motorcycle |
| 5  | bus |
| 7  | truck |

## 2. Getting footage annotated

Hand-labeling is usually the slow part. For real footage, use a dedicated
annotation tool rather than writing label files by hand — all three export
directly to YOLO format:

- **[CVAT](https://www.cvat.ai/)** — free, browser-based, good for splitting work across a team
- **[LabelImg](https://github.com/HumanSignal/labelImg)** — lightweight desktop app
- **[Roboflow](https://roboflow.com/)** — browser-based, adds dataset versioning + augmentation

A practical shortcut: run the current pretrained model over your raw
footage first (`main.py`), then only hand-correct the mistakes instead of
labeling every frame from scratch.

## 3. Utilities in `annotation_utils.py`

- `xyxy_to_yolo` / `yolo_to_xyxy` — convert between pixel boxes and YOLO's
  normalized format
- `visualize_annotations` — draw a `.txt` label file back onto its image,
  to sanity-check a batch of annotations by eye before training
- `split_dataset` — turn a flat folder of images + labels into the
  `images/{train,val}` + `labels/{train,val}` layout Ultralytics expects
- `write_data_yaml` — generate the `data.yaml` that `model.train()` /
  `model.val()` read

Example:

```python
from pathlib import Path
from dataset.annotation_utils import split_dataset, write_data_yaml

counts = split_dataset(
    images_dir=Path("raw/images"),
    labels_dir=Path("raw/labels"),
    out_dir=Path("dataset/my_traffic_data"),
    val_fraction=0.2,
)
print(counts)  # {'val': 40, 'train': 160}

write_data_yaml(
    out_path=Path("dataset/my_traffic_data/data.yaml"),
    dataset_root=Path("dataset/my_traffic_data"),
    class_names={1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
)
```

## 4. Fine-tuning on your own data (optional)

Once you have `data.yaml` pointing at a labeled split, fine-tuning the
pretrained checkpoint is a few lines with Ultralytics:

```python
from ultralytics import YOLO

model = YOLO("models/yolo11n.pt")   # start from the pretrained COCO weights
model.train(
    data="dataset/my_traffic_data/data.yaml",
    epochs=50,
    imgsz=640,
    patience=10,       # stop early if val loss plateaus
)
```

This produces a new checkpoint under `runs/detect/train/weights/best.pt`
that you can point `main.py --model` or `evaluate.py --model` at.

## 5. Evaluating

Once you have a labeled validation split, measure how well a checkpoint
actually performs with:

```
python evaluate.py --data dataset/my_traffic_data/data.yaml --model models/yolo11n.pt
```

See `evaluate.py` for what each metric (precision, recall, mAP50, mAP50-95) means.
