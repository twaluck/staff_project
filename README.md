# Conbini Humanoid Robot

A humanoid robot for Japanese convenience stores (conbini) that can handle cashier work, greet customers bilingually (JA/EN), help them find products, stock shelves, and manage the softdrinks back-room.

**This repository contains the full project — from training data, to model training, to the live perception stack, to the dialog engine, to deployment on real robot hardware.**

---

## Quick start

```bash
# 1. activate the existing venv (or create a new one)
source venv/bin/activate

# 2. install deps + the conbini_robot package itself
pip install -r requirements.txt
pip install -e .

# 3. try the existing text simulator (no camera needed)
python scripts/run_simulator.py --demo

# 4. try live customer detection on your webcam
python scripts/detect_live.py
```

---

## What's in here — the 30-second version

```
docs/        ← design documents (start with Conbini_Robot_Perception_Design_v1.docx)
hardware/    ← sensor list, wiring, calibration
data/        ← training images + labels + sound clips (YOLO layout)
models/      ← pretrained + trained model weights
training/    ← scripts that teach the models (train_customer_detector.py, etc.)
src/         ← the robot's brain (perception, product KB, dialog, robot control)
scripts/     ← runnable demos (detect_live.py, run_simulator.py, ...)
tests/       ← automated tests
deployment/  ← Docker + systemd for running on real robot hardware
```

For a complete folder-by-folder map with the "golden path" from zero to a working robot, read **[PROJECT_MAP.md](PROJECT_MAP.md)**.

---

## The design

The full Phase-1 design doc — perception pipeline, product knowledge base, bilingual dialog, privacy, roadmap — lives at:

`docs/design/Conbini_Robot_Perception_Design_v1.docx`

Read that first; it explains *why* the project is structured the way it is.

---

## Status

| Phase | Capability | State |
|-------|-----------|-------|
| 1 | See + Hear (desk prototype) | in progress |
| 2 | Product KB + barcode | folders scaffolded |
| 3 | Decision engine + bilingual dialog | templates in place |
| 4 | Store pilot | pending |

---

## License / Contact

Private R&D project. Contact: tilak (gctilak9862@gmail.com).
