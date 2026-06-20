from setuptools import setup, find_packages

setup(
    name="conbini_robot",
    version="0.2.0",
    description="Humanoid robot for Japanese convenience stores",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        # Core dialog + cashier simulation — lightweight, works on any machine
        "anthropic>=0.40.0",
        "pyyaml",
    ],
    extras_require={
        # Full robot stack (camera, YOLO, audio) — only needed on the robot itself
        "robot": [
            "ultralytics>=8.2.0",
            "opencv-python>=4.9",
            "faster-whisper",
            "silero-vad",
            "sounddevice",
            "soundfile",
            "pyaudio",
            "torch>=2.2",
            "pillow",
            "pyzbar",
        ],
    },
    python_requires=">=3.10",
)
