# Conbini Humanoid Robot — Project Map

Full folder-by-folder map of the project, from raw training data all the way to a running robot in a Japanese convenience store. Every folder has a role; nothing is decorative.

Read this file top-to-bottom once. After that, you only need the section that matches what you're working on.

---

## The whole tree at a glance

```
staff_project/                              ← project root (the folder you selected)
│
├── README.md                               ← short overview + quick-start commands
├── PROJECT_MAP.md                          ← THIS FILE — the big map
├── requirements.txt                        ← Python dependencies
├── setup.py                                ← installs src/conbini_robot as a package
├── .env                                    ← your API keys (already present, not in git)
├── .gitignore
├── venv/                                   ← your Python virtual environment (untouched)
│
├── docs/                                   ← all written documentation
│   ├── design/
│   │   └── Conbini_Robot_Perception_Design_v1.docx   ← the big Phase-1 design doc
│   └── architecture/                       ← diagrams (future)
│
├── hardware/                               ← the physical robot
│   ├── README.md                           ← setup checklist
│   ├── bom.md                              ← bill of materials (every part + price)
│   ├── wiring_map.md                       ← how each sensor connects to the Jetson
│   ├── calibration/
│   │   ├── camera_intrinsics.yaml          ← fx, fy, cx, cy, distortion (per camera)
│   │   ├── camera_extrinsics.yaml          ← where each camera sits on the body
│   │   └── mic_array_positions.yaml        ← 3D positions of the 4 mic capsules
│   └── datasheets/                         ← sensor PDFs
│
├── data/                                   ← training & evaluation data (YOLO layout)
│   ├── customer_detection/                 ← "does the robot see a customer?"
│   │   ├── images/
│   │   │   ├── train/                      ← photos for the AI to learn from
│   │   │   └── val/                        ← photos to test the AI's progress
│   │   └── labels/
│   │       ├── train/                      ← .txt files with bounding boxes
│   │       └── val/
│   ├── product_recognition/                ← "what product is this?"
│   │   ├── images/{train,val}/
│   │   └── labels/{train,val}/
│   ├── gestures/                           ← pointing, waving, hold-up-product
│   │   └── images/{train,val}/
│   ├── sound_events/                       ← non-speech audio to react to
│   │   ├── broken_glass/*.wav
│   │   ├── child_crying/*.wav
│   │   ├── object_falling/*.wav
│   │   ├── door_chime/*.wav
│   │   └── shouting/*.wav
│   ├── speech_samples/                     ← eval clips for STT
│   │   ├── ja/*.wav + *.txt
│   │   └── en/*.wav + *.txt
│   ├── customer_detection.yaml             ← YOLO "map" file for customer task
│   ├── product_recognition.yaml            ← YOLO "map" file for product task
│   └── README.md                           ← collection & labelling guide
│
├── models/                                 ← all ML model files
│   ├── pretrained/                         ← downloaded starting weights (DON'T EDIT)
│   │   └── yolov8n.pt                      ← YOLO nano, starting point for training
│   ├── trained/                            ← our own fine-tuned models (auto-generated)
│   │   ├── customer_detector/weights/best.pt      (after training)
│   │   ├── product_recognizer/weights/best.pt
│   │   ├── sound_yamnet/model.tflite
│   │   └── intent_classifier/...
│   └── README.md
│
├── training/                               ← scripts that TEACH the models
│   ├── train_customer_detector.py          ← "The Teacher" for customer YOLO
│   ├── train_product_recognizer.py         ← "The Teacher" for product YOLO
│   ├── train_sound_classifier.py           ← YAMNet fine-tune
│   ├── train_intent_classifier.py          ← DistilBERT fine-tune
│   ├── configs/
│   │   ├── customer_yolo.yaml
│   │   ├── product_clip.yaml
│   │   └── sound_yamnet.yaml
│   └── logs/                               ← TensorBoard-style run logs
│
├── src/                                    ← the robot's actual brain (library code)
│   └── conbini_robot/
│       ├── __init__.py                     ← package entry point, re-exports
│       │
│       ├── perception/                     ← turning sensors into events
│       │   ├── vision/
│       │   │   ├── customer_detector.py    ← wraps trained YOLO for live use
│       │   │   ├── face_analyzer.py        ← age bracket, gaze (privacy-first)
│       │   │   ├── gesture_recognizer.py   ← pointing / waving / hold-up
│       │   │   └── product_visual_lookup.py← CLIP embedding → SKU lookup
│       │   ├── audio/
│       │   │   ├── vad.py                  ← "is someone speaking right now?"
│       │   │   ├── language_id.py          ← JA vs EN from first 1.5s
│       │   │   ├── speech_recognizer.py    ← faster-whisper wrapper
│       │   │   └── sound_event_detector.py ← YAMNet: glass, cry, fall, ...
│       │   └── fusion/
│       │       ├── world_state.py          ← the one true "what's happening now" object
│       │       └── event_bus.py            ← async pipe between producers & consumers
│       │
│       ├── product_kb/                     ← Product Knowledge Base
│       │   ├── schema.sql                  ← SQLite table definitions
│       │   ├── kb_manager.py               ← CRUD: lookup_by_jan, lookup_by_embedding
│       │   ├── barcode_reader.py           ← JAN-13 from hardware scanner or camera
│       │   ├── product_onboarder.py        ← 30-second flow for new SKUs
│       │   └── sync_from_pos.py            ← nightly inventory refresh from store POS
│       │
│       ├── dialog/                         ← what the robot SAYS and DECIDES
│       │   ├── state_machine.py            ← 8 states: IDLE → GREETING → ...
│       │   ├── greeting_policy.py          ← bilingual greeting selector
│       │   ├── keigo_selector.py           ← sonkeigo / teineigo / plain
│       │   ├── dialog_templates.yaml       ← JA + EN phrase bank (editable)
│       │   ├── intent_handlers/
│       │   │   ├── find_product.py
│       │   │   ├── product_details.py
│       │   │   ├── age_check.py            ← alcohol/tobacco → calls staff
│       │   │   └── emergency.py            ← "help!" → pages staff + 110
│       │   └── tts/
│       │       ├── voicevox_client.py      ← Japanese voice (offline)
│       │       └── piper_client.py         ← English voice (offline)
│       │
│       ├── cashier/                        ← register + packing + staff simulator
│       │   ├── items.py                    ← product catalog (simulator)
│       │   ├── packing.py                  ← bag-packing rules (weight, temp, fragile)
│       │   ├── register.py                 ← scan, cart, checkout
│       │   └── staff.py                    ← greeting + announce_checkout + explain_packing
│       │
│       ├── stocking/                       ← shelf-stocking subsystem (placeholder)
│       │
│       └── robot_control/                  ← what the robot's BODY actually does
│           ├── greeting_motions.py         ← bow_15deg(), wave(), nod()
│           ├── navigation.py               ← lead_customer(), return_to_register()
│           └── manipulation.py             ← pick_product(), restock_shelf()
│
├── scripts/                                ← runnable entry points
│   ├── detect_live.py                      ← "The User" — run detector on live camera
│   ├── run_simulator.py                    ← text-only staff simulator (was main.py)
│   ├── run_sensor_demo.py                  ← cam + mic + greeting demo (was sensor_staff.py)
│   ├── test_barcode.py                     ← scan → lookup sanity check
│   ├── test_greeting.py                    ← greeting policy sanity check
│   └── collect_training_data.py            ← record frames for labelling
│
├── tests/                                  ← automated tests (pytest)
│   ├── test_perception.py
│   ├── test_product_kb.py
│   └── test_dialog.py
│
└── deployment/                             ← running the robot in a real store
    ├── docker/
    │   ├── Dockerfile                      ← Jetson-compatible image
    │   └── docker-compose.yml
    ├── systemd/
    │   └── conbini-robot.service           ← auto-start on boot
    └── configs/
        ├── store_config.yaml               ← per-store settings
        ├── robot_config.yaml               ← this robot's settings
        └── product_kb.sqlite               ← live product DB (generated, gitignored)
```

---

## How the pieces fit together

The robot's life cycle is a chain: **data → training → models → perception → fusion → dialog → robot body**. Each folder maps to exactly one link in that chain.

```
    data/          ──►  training/          ──►   models/trained/
  (raw photos,        (train_customer_detector.py,   (best.pt, tflite, ...)
   sounds,             train_sound_classifier.py)
   transcripts)
                                                        │
                                                        ▼
    hardware/           ◄──────  configs  ◄──────  src/conbini_robot/perception/
  (cameras, mics,                                 (loads trained models, emits events)
   barcode scanner)                                       │
                                                          ▼
                                                  src/conbini_robot/dialog/  (decides)
                                                          │
                                                          ▼
                                                  src/conbini_robot/robot_control/
                                                  (body moves, speaker talks)
```

---

## The "golden path" — from nothing to a working robot

You will walk through the project in roughly this order. Each step unlocks the next.

### Step 1 — Install the environment
```
python -m venv venv            # (already exists in your project)
source venv/bin/activate
pip install -r requirements.txt
pip install -e .               # installs conbini_robot from src/
```

### Step 2 — Collect customer images
1. Run `python scripts/collect_training_data.py` with a webcam and press `s` to save frames.
2. Sort them roughly 80/20 into `data/customer_detection/images/train/` and `.../val/`.
3. Label each image (bounding box around every person) with Label Studio or Roboflow, export in YOLO format to the matching `labels/` folder.

### Step 3 — Train the customer detector
```
python training/train_customer_detector.py --epochs 100 --batch 16
```
Output lands in `models/trained/customer_detector/<run>/weights/best.pt`.

### Step 4 — Run it live
```
python scripts/detect_live.py --weights models/trained/customer_detector/<run>/weights/best.pt
```
You should see your webcam feed with boxes around people, and a bilingual greeting printed the first time you appear.

### Step 5 — Seed the Product Knowledge Base
1. Grab a few JAN-13 barcodes from real conbini products.
2. Implement the TODOs in `src/conbini_robot/product_kb/kb_manager.py`.
3. Run `python scripts/test_barcode.py` to verify scanning + lookup round-trips.

### Step 6 — Train the product recognizer (optional stage 2)
```
python training/train_product_recognizer.py --epochs 80
```

### Step 7 — Add hearing
Implement `src/conbini_robot/perception/audio/speech_recognizer.py` using `faster-whisper`. Use `scripts/run_sensor_demo.py` as a working reference for mic + cam simultaneously.

### Step 8 — Wire the dialog engine
Fill in `src/conbini_robot/dialog/state_machine.py` and `greeting_policy.py`. The phrase bank is already in `dialog_templates.yaml` — no new phrasing needed.

### Step 9 — Move off the laptop onto real robot hardware
Follow `hardware/README.md`, calibrate cameras into `hardware/calibration/*.yaml`, then launch via the systemd unit or `docker-compose up`.

---

## Folder-by-folder responsibilities (reference)

| Folder | Owns | Produces | Consumed by |
|--------|------|----------|-------------|
| `docs/` | Design decisions | .docx / .md | Humans |
| `hardware/` | Physical setup | Calibration YAMLs | `src/conbini_robot/perception/` |
| `data/` | Ground-truth examples | Images + labels | `training/` |
| `training/` | Training procedures | `models/trained/*.pt` | `src/conbini_robot/perception/` |
| `models/` | Model weights | — | `src/conbini_robot/perception/`, `scripts/detect_live.py` |
| `src/conbini_robot/perception/` | Live inference | Observation events | `src/conbini_robot/dialog/` |
| `src/conbini_robot/product_kb/` | Product facts | Lookups by JAN or image | `src/conbini_robot/dialog/` |
| `src/conbini_robot/dialog/` | Decisions | Action intents | `src/conbini_robot/robot_control/` |
| `src/conbini_robot/cashier/` | Register + packing | Checkout results, speech | Dialog engine, scripts |
| `src/conbini_robot/robot_control/` | Motion commands | ROS messages / URDF actuations | The robot body |
| `scripts/` | Runnable demos + tests | — | Humans + CI |
| `tests/` | Automated checks | Pass/fail | CI |
| `deployment/` | Running in production | Docker / systemd artifacts | The store |

---

## What each of the user-facing commands does

| Command | Location | What it does |
|---------|----------|--------------|
| `python training/train_customer_detector.py` | training | Teach the customer-detection YOLO |
| `python training/train_product_recognizer.py` | training | Teach the product-detection YOLO |
| `python training/train_sound_classifier.py` | training | Teach the sound-event YAMNet |
| `python training/train_intent_classifier.py` | training | Teach the bilingual intent classifier |
| `python scripts/detect_live.py` | scripts | Run the trained detector on live camera |
| `python scripts/run_simulator.py` | scripts | Text-only register + packing simulator |
| `python scripts/run_sensor_demo.py` | scripts | Live cam + mic prototype with greeting |
| `python scripts/test_barcode.py` | scripts | Scan a JAN-13 and look it up |
| `python scripts/test_greeting.py` | scripts | Check the greeting policy for a simulated customer |
| `python scripts/collect_training_data.py` | scripts | Save frames from webcam for later labelling |
| `pytest tests/` | root | Run all automated tests |

---

## Where the Phase-1 design doc fits in

`docs/design/Conbini_Robot_Perception_Design_v1.docx` is the authoritative spec for everything in `src/conbini_robot/perception/`, `src/conbini_robot/product_kb/`, and `src/conbini_robot/dialog/`. When in doubt about *why* a file exists, search that document — every component here is traceable back to a numbered section of the doc.

Planned future design docs:
- **Doc 2** — Cashier subsystem (JAN scanning, PayPay/Suica/cash integrations)
- **Doc 3** — Shelf stocking & softdrinks back-room workflow
- **Doc 4** — Safety & emergency protocols (fire, earthquake, medical)

Each future doc will add code to its matching `src/conbini_robot/<subsystem>/` folder without changing anything upstream.

---

*Last updated: 2026-04-24*
