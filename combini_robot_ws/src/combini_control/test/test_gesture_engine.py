"""Gesture engine: URDF limits, every bridge gesture defined, plausible motions."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

from combini_control.gesture_engine import (
    DEFAULT_LIMITS, GESTURES, JOINTS, NECK_PRESETS, GestureEngine)
from combini_control.urdf_utils import Kinematics, parse_joint_limits

BRIDGE = Path(__file__).resolve().parents[2] / 'combini_brain' / 'combini_brain' / 'bridge_node.py'
REQUIRED = {'wave', 'wave_left', 'wave_right', 'point_left', 'point_right',
            'raise_both', 'lower_both', 'bow', 'greet', 'call_staff'}


def run(engine, seconds, dt=1 / 30):
    """Step the engine, returning the trajectory as a list of pose dicts."""
    return [engine.step(dt) for _ in range(int(round(seconds / dt)))]


def run_through_frame(engine, name, index, dt=1 / 30):
    """Step until keyframe ``index`` of gesture ``name`` (move + hold) is done."""
    remaining = len(GESTURES[name]) - index - 2   # queue length once frame index+1 starts
    pose = engine.step(dt)
    for _ in range(100000):
        if len(engine._queue) <= remaining:
            return pose
        pose = engine.step(dt)
    raise AssertionError('gesture did not progress')


def test_default_limits_match_urdf(urdf_default):
    urdf_limits = parse_joint_limits(urdf_default)
    for joint, lim in DEFAULT_LIMITS.items():
        assert urdf_limits[joint] == lim, joint


def test_every_required_gesture_is_defined():
    assert REQUIRED <= set(GESTURES)


def test_every_bridge_gesture_is_defined():
    """bridge_node.GESTURE_ACTIONS (parsed, not imported: it needs gz) ⊆ GESTURES."""
    if not BRIDGE.exists():
        pytest.skip('combini_brain not in this checkout')
    tree = ast.parse(BRIDGE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'GESTURE_ACTIONS' for t in node.targets):
            actions = ast.literal_eval(node.value)
            assert set(actions) <= set(GESTURES), set(actions) - set(GESTURES)
            return
    pytest.fail('GESTURE_ACTIONS not found in bridge_node.py')


def test_clamping_to_limits():
    engine = GestureEngine()
    assert engine.clamp('left_shoulder_pitch_joint', -2.8) == -1.57  # the historical bug
    assert engine.clamp('right_shoulder_roll_joint', 0.5) == 0.0
    assert engine.clamp('neck_tilt_joint', 1.0) == 0.52
    assert engine.clamp('left_elbow_joint', -0.3) == 0.0
    assert engine.clamped_count == 4


def test_limits_from_urdf_override_table():
    from combini_control.urdf_utils import JointLimit
    engine = GestureEngine({'neck_pan_joint': JointLimit(-0.5, 0.5, 1.0)})
    assert engine.clamp('neck_pan_joint', 1.2) == 0.5


@pytest.mark.parametrize('name', sorted(GESTURES))
def test_gesture_targets_within_limits_and_velocity(name):
    for frame in GESTURES[name]:
        for joint, value in frame.targets.items():
            lim = DEFAULT_LIMITS[joint]
            assert lim.lower <= value <= lim.upper, (name, joint, value)
    engine = GestureEngine()
    assert engine.start(name)
    dt = 1 / 30
    traj = run(engine, 20.0, dt)
    assert engine.clamped_count == 0
    prev = traj[0]
    for pose in traj:
        for j in JOINTS:
            lim = DEFAULT_LIMITS[j]
            assert lim.lower - 1e-9 <= pose[j] <= lim.upper + 1e-9
            assert abs(pose[j] - prev[j]) / dt <= lim.velocity + 1e-6, (name, j)
        prev = pose
    assert engine.active in (None,) or name == 'raise_both'


@pytest.mark.parametrize('name', sorted(set(GESTURES) - {'raise_both'}))
def test_gestures_return_to_rest(name):
    engine = GestureEngine()
    engine.start(name)
    final = run(engine, 25.0)[-1]
    assert engine.active is None
    assert all(abs(final[j]) < 1e-6 for j in JOINTS), name


def test_raise_then_lower_both():
    engine = GestureEngine()
    engine.start('raise_both')
    raised = run(engine, 5.0)[-1]
    assert raised['left_elbow_joint'] > 1.3 and raised['right_elbow_joint'] > 1.3
    engine.start('lower_both')
    final = run(engine, 5.0)[-1]
    assert all(abs(final[j]) < 1e-6 for j in JOINTS)


def test_wave_raises_the_hand_above_the_shoulder(urdf_default):
    """Forward kinematics: the wave keyframe puts the hand above the shoulder,
    out to the side, with the forearm roughly vertical."""
    kin = Kinematics(urdf_default)
    for side, sign in (('left', 1), ('right', -1)):
        engine = GestureEngine()
        engine.start(f'wave_{side}')
        pose = run_through_frame(engine, f'wave_{side}', 1)  # abduct (0) + raise (1)
        shoulder = kin.link_pose(f'{side}_shoulder_pitch_link', positions=pose)[0]
        elbow = kin.link_pose(f'{side}_elbow_link', positions=pose)[0]
        hand = kin.link_pose(f'{side}_hand_link', positions=pose)[0]
        assert hand[2] > shoulder[2] + 0.15
        assert sign * (elbow[1] - shoulder[1]) > 0.15        # upper arm out to the side
        forearm = (hand - elbow) / np.linalg.norm(hand - elbow)
        assert forearm[2] > 0.9                               # forearm ~vertical


def test_point_points_sideways_and_head_follows(urdf_default):
    kin = Kinematics(urdf_default)
    for side, sign in (('left', 1), ('right', -1)):
        engine = GestureEngine()
        engine.start(f'point_{side}')
        pose = run_through_frame(engine, f'point_{side}', 0)
        shoulder = kin.link_pose(f'{side}_shoulder_pitch_link', positions=pose)[0]
        hand = kin.link_pose(f'{side}_hand_link', positions=pose)[0]
        direction = (hand - shoulder) / np.linalg.norm(hand - shoulder)
        assert sign * direction[1] > 0.8 and direction[0] > 0.0
        assert sign * pose['neck_pan_joint'] > 0.5


def test_rest_pose_hands_hang_down(urdf_default):
    kin = Kinematics(urdf_default)
    for side in ('left', 'right'):
        shoulder = kin.link_pose(f'{side}_shoulder_pitch_link')[0]
        hand = kin.link_pose(f'{side}_hand_link')[0]
        assert hand[2] < shoulder[2] - 0.4


def test_neck_commands():
    engine = GestureEngine(head_height=1.12)
    for preset in NECK_PRESETS:
        assert engine.neck_command(preset)
    assert engine.neck_command('pan_tilt 2.0 -1.0')        # clamped, not rejected
    pose = run(engine, 3.0)[-1]
    assert pose['neck_pan_joint'] == pytest.approx(1.57)
    assert pose['neck_tilt_joint'] == pytest.approx(-0.35)
    assert engine.neck_command('look_at 1.0 1.0 1.12')
    pose = run(engine, 3.0)[-1]
    assert pose['neck_pan_joint'] == pytest.approx(math.pi / 4)
    assert pose['neck_tilt_joint'] == pytest.approx(0.0, abs=1e-9)
    assert engine.neck_command('nod') and engine.neck_command('shake')
    assert not engine.neck_command('dance')
    assert not engine.neck_command('pan_tilt a b')


def test_idle_scanning_stays_slow_and_in_limits():
    engine = GestureEngine()
    assert engine.neck_command('idle on')
    dt = 1 / 30
    traj = run(engine, 12.0, dt)
    pans = [p['neck_pan_joint'] for p in traj]
    assert max(pans) > 0.3 and min(pans) < -0.3
    assert max(abs(b - a) for a, b in zip(pans, pans[1:])) / dt <= 1.5
    engine.neck_command('idle off')
    assert not engine.idle_enabled
