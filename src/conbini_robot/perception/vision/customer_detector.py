"""
customer_detector.py
====================
Wraps the fine-tuned YOLO customer detector for live use.

Emits observation events:
    {"type": "person_detected", "track_id": 17, "bbox": [...], "confidence": 0.87,
     "distance_m": 2.1, "t": "17:04:22.105"}

Used by: src.conbini_robot.perception.fusion.world_state
Trained by: training/train_customer_detector.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_PRETRAINED = _PROJECT_ROOT / "models" / "pretrained" / "yolov8n.pt"

PERSON_HEIGHT_M = 1.7
# Rough default focal length for a typical 1280×720 webcam.
# Replace with calibrated fy from hardware/calibration/camera_intrinsics.yaml once run.
_FOCAL_PX_DEFAULT = 700.0


class CustomerDetector:
    def __init__(
        self,
        weights_path: str | Path = "models/trained/customer_detector_current.pt",
        conf: float = 0.4,
        focal_px: float = _FOCAL_PX_DEFAULT,
    ):
        self.weights_path = Path(weights_path)
        self.conf = conf
        self._focal_px = focal_px
        self._model = self._load_model()

    def _load_model(self) -> YOLO:
        if self.weights_path.exists():
            return YOLO(str(self.weights_path))
        if _PRETRAINED.exists():
            return YOLO(str(_PRETRAINED))
        # ultralytics will auto-download yolov8n.pt as a last resort
        return YOLO("yolov8n.pt")

    def detect(self, frame) -> list[dict]:
        """Run YOLO + ByteTrack on one frame. Returns one event dict per tracked person."""
        results = self._model.track(
            frame,
            persist=True,   # keeps ByteTrack state across calls
            conf=self.conf,
            classes=[0],    # COCO class 0 = person
            verbose=False,
        )
        r = results[0]
        now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        events = []

        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            track_id = int(box.id[0]) if box.id is not None else -1
            events.append({
                "type": "person_detected",
                "track_id": track_id,
                "bbox": [round(x1), round(y1), round(x2), round(y2)],
                "confidence": round(float(box.conf[0]), 3),
                "distance_m": self._estimate_distance(y2 - y1),
                "t": now_str,
            })

        return events

    def _estimate_distance(self, bbox_h_px: float) -> float | None:
        if bbox_h_px < 10:
            return None
        return round((PERSON_HEIGHT_M * self._focal_px) / bbox_h_px, 2)
