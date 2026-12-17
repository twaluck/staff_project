"""Minimal URDF helpers (joint limits, forward kinematics) without ROS imports.

Used by the gesture engine (limit clamping, look-at) and the range-sensor
model (sensor mount poses). Only revolute / continuous / fixed joints are
needed for this robot.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointLimit:
    lower: float
    upper: float
    velocity: float

    def clamp(self, value: float) -> float:
        return min(max(value, self.lower), self.upper)


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation matrix for URDF fixed-axis roll-pitch-yaw (R = Rz Ry Rx)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_matrix(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation about a (not necessarily unit) axis."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _floats(text, n):
    vals = [float(v) for v in (text or '').split()]
    return vals if len(vals) == n else [0.0] * n


def _root(urdf) -> ET.Element:
    return urdf if isinstance(urdf, ET.Element) else ET.fromstring(urdf)


def parse_joint_limits(urdf) -> dict[str, JointLimit]:
    """Limits of every revolute / prismatic joint in a URDF string or element."""
    limits = {}
    for joint in _root(urdf).findall('joint'):
        if joint.get('type') not in ('revolute', 'prismatic'):
            continue
        lim = joint.find('limit')
        if lim is None:
            continue
        limits[joint.get('name')] = JointLimit(
            float(lim.get('lower', 0.0)), float(lim.get('upper', 0.0)),
            float(lim.get('velocity', 0.0)) or math.inf)
    return limits


class Kinematics:
    """Tree forward kinematics for a URDF (positions in metres, root frame)."""

    def __init__(self, urdf):
        self.joints = {}  # child link -> (joint name, parent, xyz, R_origin, type, axis)
        for joint in _root(urdf).findall('joint'):
            origin = joint.find('origin')
            xyz = np.array(_floats(origin.get('xyz') if origin is not None else None, 3))
            rpy = _floats(origin.get('rpy') if origin is not None else None, 3)
            axis_el = joint.find('axis')
            axis = _floats(axis_el.get('xyz') if axis_el is not None else '1 0 0', 3)
            self.joints[joint.find('child').get('link')] = (
                joint.get('name'), joint.find('parent').get('link'), xyz,
                rpy_matrix(*rpy), joint.get('type'), axis)

    def link_pose(self, link: str, root: str = 'base_footprint',
                  positions: dict[str, float] | None = None):
        """(position, rotation) of ``link`` in ``root`` for the given joint positions."""
        positions = positions or {}
        pos, rot = np.zeros(3), np.eye(3)
        current = link
        while current != root:
            if current not in self.joints:
                raise KeyError(f"link '{link}' is not connected to '{root}'")
            name, parent, xyz, r_origin, jtype, axis = self.joints[current]
            r = r_origin
            if jtype in ('revolute', 'continuous') and positions.get(name):
                r = r_origin @ axis_angle_matrix(axis, positions[name])
            pos = r @ pos + xyz
            rot = r @ rot
            current = parent
        return pos, rot
