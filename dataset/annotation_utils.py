"""
Dataset preparation utilities.

YOLO annotation format
-----------------------
Each image `foo.jpg` has a matching `foo.txt` with one line per object:

    <class_id> <x_center> <y_center> <width> <height>

All four numbers are normalized to [0, 1] by dividing by the image's width
or height, so the same label file works regardless of how the image gets
resized later. A background image (no objects) is represented by an empty
.txt file, not a missing one.

This module provides the boring-but-necessary plumbing around that format:
converting to/from pixel coordinates, drawing labels back onto an image so
you can sanity-check an annotation by eye, splitting a folder of annotated
images into train/val, and writing the data.yaml that ties it together for
`model.train()` / `model.val()`.

For the actual annotating (drawing boxes on new footage), use a dedicated
tool rather than hand-writing label files:
  * CVAT (cvat.ai) - free, browser-based, good for team annotation
  * LabelImg - lightweight desktop app, writes YOLO format directly
  * Roboflow - browser-based, includes augmentation + hosting
All three can export directly in YOLO format.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def xyxy_to_yolo(box: tuple[float, float, float, float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Pixel (x1,y1,x2,y2) -> normalized YOLO (x_center, y_center, w, h)."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h


def yolo_to_xyxy(box: tuple[float, float, float, float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Normalized YOLO (x_center, y_center, w, h) -> pixel (x1, y1, x2, y2)."""
    cx, cy, w, h = box
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h
    return x1, y1, x2, y2


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO .txt label file into a list of (class_id, cx, cy, w, h)."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        cls_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def write_yolo_labels(label_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def visualize_annotations(image_path: Path, label_path: Path, class_names: dict[int, str],
                           out_path: Path | None = None) -> np.ndarray:
    """Draw an existing YOLO label file onto its image, to sanity-check by eye."""
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    for cls_id, cx, cy, bw, bh in read_yolo_labels(label_path):
        x1, y1, x2, y2 = (int(v) for v in yolo_to_xyxy((cx, cy, bw, bh), w, h))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        name = class_names.get(cls_id, str(cls_id))
        cv2.putText(img, name, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
    return img


def split_dataset(images_dir: Path, labels_dir: Path, out_dir: Path,
                   val_fraction: float = 0.2, seed: int = 42) -> dict[str, int]:
    """
    Split a flat folder of (image, label) pairs into train/val subfolders
    following the layout Ultralytics expects:

        out_dir/images/train, out_dir/images/val
        out_dir/labels/train, out_dir/labels/val
    """
    images = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    random.Random(seed).shuffle(images)

    n_val = max(1, int(len(images) * val_fraction)) if images else 0
    splits = {"val": images[:n_val], "train": images[n_val:]}

    counts = {}
    for split_name, split_images in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_path in split_images:
            shutil.copy2(img_path, img_out / img_path.name)
            label_src = labels_dir / (img_path.stem + ".txt")
            label_dst = lbl_out / (img_path.stem + ".txt")
            if label_src.exists():
                shutil.copy2(label_src, label_dst)
            else:
                label_dst.write_text("")  # background image, empty label is valid
        counts[split_name] = len(split_images)
    return counts


def write_data_yaml(out_path: Path, dataset_root: Path, class_names: dict[int, str]) -> None:
    lines = [
        f"path: {dataset_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for cid in sorted(class_names):
        lines.append(f"  {cid}: {class_names[cid]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
