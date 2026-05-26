#!/usr/bin/env python3
"""
train_sound_classifier.py
==========================
Fine-tunes YAMNet on conbini sound events:
  broken_glass, child_crying, object_falling, door_chime, shouting, background.

Uses TensorFlow + TensorFlow-Hub YAMNet as the feature extractor, with a small
classification head trained on our labelled clips under data/sound_events/.

Outputs models/trained/sound_yamnet/<run>/model.tflite for edge deployment.

Usage:
    python training/train_sound_classifier.py --epochs 50
"""

from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sound_events"
OUT_DIR = ROOT / "models" / "trained" / "sound_yamnet"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    print(f"[TODO] Load YAMNet via tensorflow_hub, wire head layer, train on {DATA_DIR}")
    print(f"[TODO] Export to TFLite -> {OUT_DIR / 'model.tflite'}")
    print("This is a stub. Implement when you have labeled sound_event clips.")


if __name__ == "__main__":
    main()
