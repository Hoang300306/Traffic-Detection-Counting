from __future__ import annotations

import argparse
import json

from ultralytics import YOLO


def compute_iou(box_a: tuple[float, float, float, float],
                 box_b: tuple[float, float, float, float]) -> float:
    """
    Minimal from-scratch IoU implementation (xyxy pixel coords), kept here
    purely so the concept the headline metrics are built on is transparent
    and not just "a number a library prints". Ultralytics' own val() below
    uses its own optimized/vectorized version of the same idea at scale.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0.0


def run_evaluation(data_yaml: str, model_path: str, imgsz: int = 640, conf: float = 0.25) -> dict:
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=imgsz, conf=conf, verbose=True)

    summary = {
        "model": model_path,
        "data": data_yaml,
        "precision_mean": float(metrics.box.mp),
        "recall_mean": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class": {},
    }
    try:
        class_names = metrics.names
        for pos, cls_id in enumerate(metrics.box.ap_class_index):
            name = class_names.get(int(cls_id), str(cls_id))
            summary["per_class"][name] = {
                "ap50": float(metrics.box.ap50[pos]),
                "ap50_95": float(metrics.box.ap[pos]),
            }
    except Exception:
        pass  # per-class breakdown is a bonus, don't fail the whole run over it

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the vehicle detector against a labeled validation set")
    p.add_argument("--data", required=True, help="Path to a YOLO-format data.yaml")
    p.add_argument("--model", default="models/yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out", default="output/eval_summary.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_evaluation(args.data, args.model, args.imgsz, args.conf)

    print("\n=== Evaluation summary ===")
    print(json.dumps(summary, indent=2))

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
