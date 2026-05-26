# Models

| Folder | Contents |
|--------|----------|
| `pretrained/` | Downloaded starting weights (never edit) |
| `trained/` | Our fine-tuned checkpoints (auto-versioned by training runs) |

## Starting weights expected in `pretrained/`
- `yolov8n.pt` — YOLO customer/product detector base
- `whisper-large-v3.pt` — speech recognition (downloaded on first use of faster-whisper)
- `clip-vit-b16.pt` — visual product embedding backbone
- `yamnet.tflite` — sound event base

## Versioning
Every training run writes to `trained/<task>_<date>_<hash>/best.pt`. The active production model is symlinked as `trained/<task>_current.pt`.
