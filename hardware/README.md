# Hardware Setup

Robot sensor suite and calibration files. See `docs/design/Conbini_Robot_Perception_Design_v1.docx` Section 4.

## Contents
- `bom.md` — full bill of materials (every part number)
- `wiring_map.md` — how every sensor physically connects to the compute unit
- `calibration/` — intrinsic and extrinsic calibration YAMLs produced during robot assembly
- `datasheets/` — PDFs of sensor datasheets (RealSense, ReSpeaker, barcode scanner)

## Hardware checklist
- [ ] RealSense D455 mounted in head, USB3 cable routed
- [ ] ReSpeaker v2 mic array at chest, USB cable
- [ ] Honeywell Xenon 1950g barcode scanner paired (Bluetooth or USB)
- [ ] Two front-facing speakers wired to audio amp
- [ ] Wrist cameras on each forearm (Raspberry Pi HQ modules)
- [ ] IMU (BMI270) on head assembly
- [ ] Emergency stop button accessible on torso
