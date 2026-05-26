# Wiring Map

```
                   ┌────────────────────┐
                   │ Jetson Orin NX     │
                   │ (torso, ventilated)│
                   └────────┬───────────┘
     USB3 ─────────────────┤├────────── RealSense D455 (head)
     USB2 ─────────────────┤├────────── ReSpeaker Mic Array v2 (chest)
     USB3 ─────────────────┤├────────── Arducam wide-angle (chest)
     USB3 ─────────────────┤├────────── Wrist camera L (forearm L)
     USB3 ─────────────────┤├────────── Wrist camera R (forearm R)
     I2C  ─────────────────┤├────────── BMI270 IMU (head)
     3.5mm out ────────────┤├────────── Audio amp → 2× speakers
     Bluetooth ────────────┤├────────── Honeywell Xenon 1950g scanner
     GPIO ─────────────────┤├────────── Emergency stop button
     Ethernet ─────────────┤├────────── In-store LAN (nightly POS sync)
```

Route all USB cables through torso cable guides; keep mic array away from motor PWM lines to reduce EMI.
