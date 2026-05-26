#!/usr/bin/env python3
"""
train_product_recognizer.py
===========================
Stage 1: YOLO detects product regions (onigiri, bento, drink_bottle, ...).
Stage 2: CLIP embeds each crop and we do KNN against the product KB's
         `visual_embedding` column for fine-grained SKU identification.

This script handles Stage 1 (YOLO class detection).
Stage 2 embedding generation lives in training/build_clip_index.py (TODO).

Usage:
    python training/train_product_recognizer.py
    python training/train_product_recognizer.py --epochs 80
"""

from __future__ import annotations
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "product_recognition.yaml"
BASE_WEIGHTS = ROOT / "models" / "pretrained" / "yolov8n.pt"
OUT_DIR = ROOT / "models" / "trained"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    args = p.parse_args()

    if not DATA_YAML.exists():
        raise SystemExit(f"[ERROR] Missing {DATA_YAML}")

    model = YOLO(str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolov8n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(OUT_DIR),
        name="product_recognizer",
        plots=True,
    )
    print(f"[DONE] {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
