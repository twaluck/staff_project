#!/usr/bin/env python3
"""
detect_live.py — "The User"
============================
Runs the trained customer detector on a live camera feed. Emits a greeting
event the first time a person is detected (so you can test the full
see -> react loop before the dialog engine is wired up).

Usage:
    python scripts/detect_live.py                           # default webcam (id 0)
    python scripts/detect_live.py --source 1                # second webcam
    python scripts/detect_live.py --source path/to/video.mp4
    python scripts/detect_live.py --weights models/trained/customer_detector/weights/best.pt
    python scripts/detect_live.py --no-display              # headless (for robot)
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_TRAINED = ROOT / "models" / "trained" / "customer_detector" / "weights" / "best.pt"
DEFAULT_WEIGHTS_PRETRAINED = ROOT / "models" / "pretrained" / "yolov8n.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the customer detector on live camera.")
    p.add_argument("--source", type=str, default="0",
                   help="Camera index (e.g. '0', '1') or path to video file")
    p.add_argument("--weights", type=str, default=None,
                   help="Path to .pt weights. Defaults to trained if present, else pretrained.")
    p.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    p.add_argument("--no-display", action="store_true", help="Don't open an OpenCV window")
    p.add_argument("--greet-class", type=str, default="person",
                   help="Class name that triggers a greeting event")
    return p.parse_args()


def pick_weights(user_choice: str | None) -> Path:
    if user_choice:
        p = Path(user_choice)
        if not p.exists():
            raise SystemExit(f"[ERROR] --weights not found: {p}")
        return p
    if DEFAULT_WEIGHTS_TRAINED.exists():
        return DEFAULT_WEIGHTS_TRAINED
    if DEFAULT_WEIGHTS_PRETRAINED.exists():
        return DEFAULT_WEIGHTS_PRETRAINED
    print("[WARN] No local weights found. Falling back to ultralytics yolov8n.pt (auto-download).")
    return Path("yolov8n.pt")


def resolve_source(s: str):
    return int(s) if s.isdigit() else s


def greet(language_hint: str = "ja") -> None:
    """Placeholder greeting: prints bilingual welcome. Will wire into TTS later."""
    msg_ja = "いらっしゃいませ / Welcome."
    print(f"\n[ROBOT] {msg_ja}\n")


def main() -> None:
    args = parse_args()
    weights_path = pick_weights(args.weights)
    print(f"[INFO] Loading model: {weights_path}")
    model = YOLO(str(weights_path))

    cap = cv2.VideoCapture(resolve_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open video source: {args.source}")

    already_greeted = False
    last_greet_time = 0.0
    print("[INFO] Starting detection loop. Press 'q' to quit.\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of stream.")
                break

            results = model(frame, conf=args.conf, verbose=False)
            r = results[0]

            # Check for greet-class detection
            names = r.names
            saw_customer = any(names[int(b.cls)] == args.greet_class for b in r.boxes)
            now = time.time()
            if saw_customer and (not already_greeted or now - last_greet_time > 30):
                greet()
                already_greeted = True
                last_greet_time = now

            # Visualise
            if not args.no_display:
                annotated = r.plot()
                cv2.imshow("Conbini Robot — customer detector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("[INFO] Shut down.")


if __name__ == "__main__":
    main()
