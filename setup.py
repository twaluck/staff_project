from setuptools import setup, find_packages

setup(
    name="conbini_robot",
    version="0.2.0",
    description="Humanoid robot for Japanese convenience stores",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "anthropic>=0.40.0",
        "ultralytics>=8.2.0",
        "opencv-python>=4.9",
        "pyyaml",
    ],
    python_requires=">=3.10",
)
