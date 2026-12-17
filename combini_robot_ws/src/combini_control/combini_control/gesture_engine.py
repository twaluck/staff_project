"""Gesture / neck motion engine for the combini robot (no ROS imports).

Every gesture is a list of keyframes (partial joint targets + move time +
hold time). The engine

* clamps every target to the URDF joint limits (table below, or limits parsed
  from robot_description), so no command can exceed what the MG996R servos and
  the simulated joints allow,
* stretches each move so no joint exceeds ``speed_fraction`` x its URDF
  velocity limit, and interpolates with a smooth (cosine) profile,
* lets a new gesture interrupt the current one from the current pose.

Arm kinematics of this URDF (worked out with forward kinematics, see
test/test_gesture_engine.py):
  shoulder_pitch (axis y) : -1.57 = arm straight forward, max raise is horizontal
  shoulder_roll  (axis x) : abduction, left 0..+1.40, right -1.40..0 (outward)
  elbow          (axis y) : 0..2.27, bends the forearm *backward* when the arm
                            hangs; with the arm abducted and shoulder_pitch
                            ≈ +1.45 the elbow axis points forward, so elbow
                            ≈ +1.45 raises the forearm vertically (wave pose).
  wrist          (axis z) : forearm twist ±1.57
  neck_pan (z) ±1.57 (+ = look left), neck_tilt (y) -0.35..+0.52 (+ = look down)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from combini_control.urdf_utils import JointLimit

NECK_JOINTS = ('neck_pan_joint', 'neck_tilt_joint')
ARM_JOINTS = (
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_elbow_joint', 'left_wrist_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
    'right_elbow_joint', 'right_wrist_joint',
)
JOINTS = NECK_JOINTS + ARM_JOINTS

# Copied from combini_description/urdf (verified against xacro output by
# test_gesture_engine.test_default_limits_match_urdf). Used when the node has
# no robot_description parameter.
DEFAULT_LIMITS = {
    'neck_pan_joint': JointLimit(-1.57, 1.57, 1.5),
    'neck_tilt_joint': JointLimit(-0.35, 0.52, 1.5),
    'left_shoulder_pitch_joint': JointLimit(-1.57, 1.57, 1.57),
    'left_shoulder_roll_joint': JointLimit(0.0, 1.40, 1.57),
    'left_elbow_joint': JointLimit(0.0, 2.27, 1.57),
    'left_wrist_joint': JointLimit(-1.57, 1.57, 1.57),
    'right_shoulder_pitch_joint': JointLimit(-1.57, 1.57, 1.57),
    'right_shoulder_roll_joint': JointLimit(-1.40, 0.0, 1.57),
    'right_elbow_joint': JointLimit(0.0, 2.27, 1.57),
    'right_wrist_joint': JointLimit(-1.57, 1.57, 1.57),
}

REST = {j: 0.0 for j in JOINTS}


@dataclass
class Keyframe:
    targets: dict          # joint -> position (rad); omitted joints keep their target
    move_s: float = 0.6    # nominal move time (stretched to respect velocity limits)
    hold_s: float = 0.0    # dwell after reaching the targets


def arm(side: str, pitch=0.0, roll_out=0.0, elbow=0.0, wrist=0.0) -> dict:
    """Targets for one arm. ``roll_out`` > 0 abducts outward on either side."""
    sign = 1.0 if side == 'left' else -1.0
    return {f'{side}_shoulder_pitch_joint': pitch,
            f'{side}_shoulder_roll_joint': sign * roll_out,
            f'{side}_elbow_joint': elbow,
            f'{side}_wrist_joint': wrist}


def neck(pan=0.0, tilt=0.0) -> dict:
    return {'neck_pan_joint': pan, 'neck_tilt_joint': tilt}


def _arms_down(*sides) -> list[Keyframe]:
    """Return arms to rest without sweeping the forearm through the torso:
    first fold pitch / elbow back, then adduct."""
    first, second = {}, {}
    for side in sides:
        first.update({f'{side}_shoulder_pitch_joint': 0.0, f'{side}_elbow_joint': 0.0,
                      f'{side}_wrist_joint': 0.0})
        second.update({f'{side}_shoulder_roll_joint': 0.0})
    return [Keyframe(first, 0.8), Keyframe(second, 0.6)]


def _hand_up(side: str, hold_s=0.0) -> list[Keyframe]:
    """Abduct, then raise the forearm vertically (see module docstring)."""
    return [Keyframe(arm(side, roll_out=1.35), 0.7),
            Keyframe(arm(side, pitch=1.45, roll_out=1.35, elbow=1.45), 0.8, hold_s)]


def _wave(side: str, cycles=3) -> list[Keyframe]:
    frames = _hand_up(side)
    for _ in range(cycles):  # forearm swings side-to-side in the frontal plane
        frames += [Keyframe(arm(side, 1.45, 1.35, 1.15), 0.35),
                   Keyframe(arm(side, 1.45, 1.35, 1.75), 0.35)]
    frames.append(Keyframe(arm(side, 1.45, 1.35, 1.45), 0.3))
    return frames + _arms_down(side)


def _point(side: str) -> list[Keyframe]:
    pan = 0.7 if side == 'left' else -0.7  # look where we point
    return [Keyframe({**arm(side, pitch=-0.6, roll_out=1.2), **neck(pan, 0.1)}, 0.9, 2.5),
            Keyframe(neck(0.0, 0.0), 0.5)] + _arms_down(side)


def _bow() -> list[Keyframe]:
    lean = {**arm('left', pitch=-0.25), **arm('right', pitch=-0.25)}
    return [Keyframe({**neck(0.0, 0.50), **lean}, 0.8, 1.2),
            Keyframe({**neck(0.0, 0.0), **arm('left'), **arm('right')}, 0.8)]


def _nod(depth=0.30, times=1) -> list[Keyframe]:
    frames = []
    for _ in range(times):
        frames += [Keyframe(neck(0.0, depth), 0.35, 0.15), Keyframe(neck(0.0, 0.0), 0.35)]
    return frames


GESTURES: dict[str, list[Keyframe]] = {
    'wave_right': _wave('right'),
    'wave_left': _wave('left'),
    'wave': _wave('right'),
    'point_left': _point('left'),
    'point_right': _point('right'),
    # raise_both holds until lower_both (historical semantics)
    'raise_both': [Keyframe({**arm('left', roll_out=1.35), **arm('right', roll_out=1.35)}, 0.7),
                   Keyframe({**arm('left', 1.45, 1.35, 1.45), **arm('right', 1.45, 1.35, 1.45)},
                            0.8)],
    'lower_both': _arms_down('left', 'right') + [Keyframe(neck(0.0, 0.0), 0.5)],
    'bow': _bow(),
    'greet': _nod(0.30) + _wave('right', cycles=2),
    'call_staff': [Keyframe(neck(-0.5, -0.15), 0.5),
                   *_hand_up('right', hold_s=3.0),
                   Keyframe(neck(0.0, 0.0), 0.5),
                   *_arms_down('right')],
}

NECK_PRESETS = {
    'center': neck(0.0, 0.0),
    'look_left': neck(0.8, 0.0),
    'look_right': neck(-0.8, 0.0),
    'look_up': neck(0.0, -0.3),
    'look_down': neck(0.0, 0.4),
}
NECK_SEQUENCES = {
    'nod': _nod(0.30, times=2),
    'shake': [Keyframe(neck(0.5, 0.0), 0.35), Keyframe(neck(-0.5, 0.0), 0.5),
              Keyframe(neck(0.5, 0.0), 0.5), Keyframe(neck(0.0, 0.0), 0.35)],
}


class GestureEngine:
    """Keyframe player with joint-limit clamping and velocity limiting."""

    def __init__(self, limits: dict[str, JointLimit] | None = None,
                 speed_fraction: float = 0.8, head_height: float = 1.12,
                 log=None):
        self.limits = dict(DEFAULT_LIMITS)
        if limits:
            self.limits.update({j: lim for j, lim in limits.items() if j in DEFAULT_LIMITS})
        self.speed_fraction = speed_fraction
        self.head_height = head_height     # neck_tilt axis above base_footprint (m)
        self.log = log or (lambda _msg: None)
        self.pos = {j: self.clamp(j, REST[j]) for j in JOINTS}
        self.target = dict(self.pos)
        self.clamped_count = 0
        self.idle_enabled = False
        self._idle_phase = 0.0
        self._queue: list[Keyframe] = []
        self._start: dict = {}
        self._goal: dict = {}
        self._t = 0.0
        self._move = 0.0
        self._hold = 0.0
        self.active: str | None = None

    # ── limits ───────────────────────────────────────────────────────────
    def clamp(self, joint: str, value: float) -> float:
        lim = self.limits[joint]
        clamped = lim.clamp(float(value))
        if abs(clamped - value) > 1e-9:
            self.clamped_count += 1
            self.log(f'{joint}: target {value:.3f} clamped to [{lim.lower}, {lim.upper}]')
        return clamped

    # ── commands ─────────────────────────────────────────────────────────
    def start(self, name: str) -> bool:
        if name not in GESTURES:
            return False
        self._play(name, GESTURES[name])
        return True

    def neck_command(self, text: str) -> bool:
        """Handle a /neck_command string; returns False if not understood.

        center | look_left | look_right | look_up | look_down | nod | shake
        pan_tilt <pan> <tilt>          absolute joint angles (rad)
        look_at <x> <y> <z>            point in base_footprint (m)
        idle on | idle off             slow scanning when nothing else runs
        """
        parts = text.strip().split()
        if not parts:
            return False
        cmd, args = parts[0].lower(), parts[1:]
        try:
            if cmd in NECK_PRESETS:
                self._play(f'neck:{cmd}', [Keyframe(NECK_PRESETS[cmd], 0.5)])
            elif cmd in NECK_SEQUENCES:
                self._play(f'neck:{cmd}', NECK_SEQUENCES[cmd])
            elif cmd == 'pan_tilt' and len(args) == 2:
                self._play('neck:pan_tilt', [Keyframe(neck(float(args[0]), float(args[1])), 0.4)])
            elif cmd == 'look_at' and len(args) == 3:
                pan, tilt = self.look_at_angles(*(float(a) for a in args))
                self._play('neck:look_at', [Keyframe(neck(pan, tilt), 0.4)])
            elif cmd == 'idle' and args and args[0].lower() in ('on', 'off'):
                self.idle_enabled = args[0].lower() == 'on'
            else:
                return False
        except ValueError:
            return False
        return True

    def look_at_angles(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Neck (pan, tilt) to face a point given in base_footprint (m)."""
        pan = math.atan2(y, x)
        tilt = math.atan2(self.head_height - z, math.hypot(x, y))  # + = look down
        return pan, tilt

    def _play(self, name: str, frames: list[Keyframe]):
        self.active = name
        self._queue = list(frames)
        self._next_frame()

    def _next_frame(self):
        if not self._queue:
            self.active = None
            self._goal = {}
            return
        frame = self._queue.pop(0)
        self._start = dict(self.pos)
        self._goal = {j: self.clamp(j, v) for j, v in frame.targets.items()}
        self.target.update(self._goal)
        # Stretch the move so no joint exceeds speed_fraction x velocity limit.
        # Cosine profile peak speed = (pi/2) * delta / T.
        needed = 0.0
        for j, goal in self._goal.items():
            vmax = self.limits[j].velocity * self.speed_fraction
            needed = max(needed, (math.pi / 2) * abs(goal - self._start[j]) / vmax)
        self._move = max(frame.move_s, needed, 1e-3)
        self._hold = frame.hold_s
        self._t = 0.0

    # ── time stepping ────────────────────────────────────────────────────
    def step(self, dt: float) -> dict[str, float]:
        """Advance by dt seconds, return commanded joint positions."""
        if self._goal:
            self._t += dt
            s = min(self._t / self._move, 1.0)
            w = 0.5 - 0.5 * math.cos(math.pi * s)
            for j, goal in self._goal.items():
                self.pos[j] = self._start[j] + w * (goal - self._start[j])
            if self._t >= self._move + self._hold:
                self._next_frame()
        elif self.idle_enabled:
            # Gentle scanning: ±0.35 rad pan, 10 s period, eased in from the
            # current position so enabling idle never jumps.
            self._idle_phase += dt
            pan_goal = 0.35 * math.sin(2 * math.pi * self._idle_phase / 10.0)
            for j, goal in (('neck_pan_joint', pan_goal), ('neck_tilt_joint', 0.05)):
                vmax = self.limits[j].velocity * self.speed_fraction * dt
                self.pos[j] += max(-vmax, min(vmax, self.clamp(j, goal) - self.pos[j]))
        return dict(self.pos)
