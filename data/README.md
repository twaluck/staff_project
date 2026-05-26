# Training & Evaluation Data

Folder layout matches the YOLOv8 convention: each task has parallel `images/` and `labels/` trees with `train/` and `val/` splits.

## Tasks
| Task | Folder | Label format |
|------|--------|--------------|
| Customer / person detection | `customer_detection/` | YOLO txt |
| Product-class detection | `product_recognition/` | YOLO txt |
| Gesture (pointing, wave, hold-up) | `gestures/` | YOLO txt |
| Sound event classification | `sound_events/` | one folder per class |
| Speech samples for STT eval | `speech_samples/{ja,en}/` | wav + transcript |

## Collection guidelines
- Customer detection: shoot real store visits at different times of day. Include masked faces, coats, schoolbags.
- Product recognition: 20+ photos per SKU from multiple angles; front, back, both sides. Consistent lighting.
- Sound events: capture in-store with real ambient noise; 2–4 second clips.
- Always get permission from customers. Never retain face data beyond labeling.

## Labeling tools
- Vision: Label Studio or Roboflow (YOLO export)
- Audio: Audacity + per-file JSON (start_ms, end_ms, class)
