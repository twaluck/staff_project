#!/usr/bin/env python3
"""
train_customer_detector.py — "The Teacher"
===========================================
Fine-tunes YOLOv8 on the customer-detection dataset so the robot can spot
customers entering the store. Uses the Ultralytics YOLO library.

Usage:
    # from project root, with venv active and requirements installed:
    python training/train_customer_detector.py
    python training/train_customer_detector.py --epochs 50 --imgsz 640 --batch 16

Inputs:
    - data/customer_detection/images/{train,val}/*.jpg
    - data/customer_detection/labels/{train,val}/*.txt
    - data/customer_detection.yaml
    - models/pretrained/yolov8n.pt          (starting weights)

Outputs:
    - models/trained/customer_detector/<run>/weights/best.pt
    - models/trained/customer_detector/<run>/weights/last.pt
    - training/logs/<run>/                  (metrics, confusion matrix, etc.)
"""

from __future__ import annotations
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "customer_detection.yaml"
BASE_WEIGHTS = ROOT / "models" / "pretrained" / "yolov8n.pt"
OUT_DIR = ROOT / "models" / "trained"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the customer detector (YOLOv8).")
    p.add_argument("--epochs",  type=int,   default=100, help="Training epochs")
    p.add_argument("--imgsz",   type=int,   default=640, help="Training image size")
    p.add_argument("--batch",   type=int,   default=16,  help="Batch size")
    p.add_argument("--device",  type=str,   default="0", help="CUDA device id, 'cpu', or 'mps'")
    p.add_argument("--name",    type=str,   default="customer_detector", help="Run name")
    p.add_argument("--patience", type=int,  default=30, help="Early stopping patience")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not DATA_YAML.exists():
        raise SystemExit(f"[ERROR] Missing data config: {DATA_YAML}")
    if not BASE_WEIGHTS.exists():
        print(f"[WARN]  Pretrained weights not found at {BASE_WEIGHTS}.")
        print("        Ultralytics will auto-download yolov8n.pt on first run.")

    print(f"[INFO] Loading base weights: {BASE_WEIGHTS if BASE_WEIGHTS.exists() else 'yolov8n.pt (auto)'}")
    model = YOLO(str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolov8n.pt")

    print(f"[INFO] Training on {DATA_YAML}")
    print(f"       epochs={args.epochs}  imgsz={args.imgsz}  batch={args.batch}  device={args.device}")

    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(OUT_DIR),
        name=args.name,
        patience=args.patience,
        exist_ok=False,
        plots=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[DONE] Best weights: {best}")
    print(f"       Use them in scripts/detect_live.py with --weights {best}")


if __name__ == "__main__":
    main()
