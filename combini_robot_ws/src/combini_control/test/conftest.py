"""Shared fixtures: the robot URDF expanded from the xacro in the source tree."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Make the package importable when pytest runs from the source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

XACRO = (Path(__file__).resolve().parents[2]
         / 'combini_description' / 'urdf' / 'combini_robot.urdf.xacro')


def expand_xacro(*args: str) -> str:
    """Run xacro on the source-tree robot (needs a sourced ROS + workspace)."""
    if shutil.which('xacro') is None:
        pytest.skip('xacro not on PATH (source /opt/ros/jazzy and the workspace)')
    result = subprocess.run(['xacro', str(XACRO), *args], capture_output=True, text=True)
    if result.returncode != 0:
        if 'find' in result.stderr and 'combini_description' in result.stderr:
            pytest.skip('combini_description not on the ament index (source install/)')
        raise AssertionError(result.stderr)
    return result.stdout


@pytest.fixture(scope='session')
def urdf_default():
    return expand_xacro()
