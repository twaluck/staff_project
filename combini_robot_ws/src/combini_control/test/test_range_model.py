"""Range-sensor measurement model: cone mask, floor rejection, noise, REP 117."""
import math

import numpy as np
import pytest

from combini_control.range_model import (
    RangeModel, RaySensorSpec, parse_range_sensors, points_from_ranges)

from conftest import expand_xacro


def ultrasonic_spec(mount_z=0.11, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return RaySensorSpec(
        name='ultrasonic_front', kind='ultrasonic', topic='/ultrasonic/front',
        frame_id='front_ultrasonic_link', h_samples=9, v_samples=9,
        h_min=-0.2618, h_max=0.2618, v_min=-0.2618, v_max=0.2618,
        min_range=0.02, max_range=4.0, mount_z=mount_z,
        mount_rot=[[c, -s, 0], [s, c, 0], [0, 0, 1]])


def floor_ranges(spec):
    """Ranges of a scene that only contains the floor plane."""
    _, el = spec.angles()
    with np.errstate(divide='ignore'):
        r = np.where(el < 0, spec.mount_z / np.sin(-np.minimum(el, -1e-12)), np.inf)
    return np.where(r <= spec.max_range, r, np.inf)


def wall_ranges(spec, distance):
    """Ranges to a wall perpendicular to the boresight (no floor)."""
    az, el = spec.angles()
    r = distance / (np.cos(az) * np.cos(el))
    return np.where(r <= spec.max_range, r, np.inf)


@pytest.mark.parametrize('yaw', [0.0, math.pi / 2, math.pi, -math.pi / 2])
def test_floor_only_is_rejected(yaw):
    spec = ultrasonic_spec(yaw=yaw)
    model = RangeModel(spec, noise=False)
    assert model.measure(floor_ranges(spec)) == math.inf


def test_floor_visible_without_rejection():
    spec = ultrasonic_spec()
    model = RangeModel(spec, noise=False, reject_floor=False)
    # Lowest in-cone ray hits the floor at h / sin(15 deg) ~ 0.42 m.
    assert model.measure(floor_ranges(spec)) == pytest.approx(0.11 / math.sin(0.2618), rel=0.05)


def test_wall_distance_and_floor_together():
    spec = ultrasonic_spec()
    model = RangeModel(spec, noise=False)
    ranges = np.minimum(wall_ranges(spec, 1.5), floor_ranges(spec))
    assert model.measure(ranges) == pytest.approx(1.5, abs=1e-6)


def test_grid_corner_outside_cone_is_ignored():
    spec = ultrasonic_spec(mount_z=10.0)  # far above the floor
    model = RangeModel(spec, noise=False)
    ranges = np.full(spec.h_samples * spec.v_samples, np.inf)
    ranges[0] = 1.0  # lowest-left corner: 15 deg az and 15 deg el -> ~21 deg off-axis
    assert model.measure(ranges) == math.inf
    ranges[spec.h_samples * (spec.v_samples // 2) + spec.h_samples // 2] = 2.0  # boresight
    assert model.measure(ranges) == pytest.approx(2.0)


def test_nothing_in_range_and_too_close():
    spec = ultrasonic_spec(mount_z=10.0)
    model = RangeModel(spec, noise=False)
    n = spec.h_samples * spec.v_samples
    assert model.measure(np.full(n, np.inf)) == math.inf
    ranges = np.full(n, np.inf)
    ranges[n // 2] = -np.inf  # gz: closer than the near clip
    assert model.measure(ranges) == -math.inf


def test_points_path_matches_ranges_path():
    spec = ultrasonic_spec()
    model = RangeModel(spec, noise=False)
    ranges = np.minimum(wall_ranges(spec, 0.8), floor_ranges(spec))
    assert model.measure_points(points_from_ranges(spec, ranges)) == pytest.approx(0.8)


def test_noise_is_seeded_and_has_datasheet_sigma():
    spec = ultrasonic_spec(mount_z=10.0)
    ranges = wall_ranges(spec, 2.0)
    a = [RangeModel(spec, seed=7).measure(ranges) for _ in range(1)]
    b = [RangeModel(spec, seed=7).measure(ranges) for _ in range(1)]
    assert a == b
    model = RangeModel(spec, seed=1)
    samples = np.array([model.measure(ranges) for _ in range(4000)])
    expected = math.hypot(0.01, 0.01 * 2.0)
    assert samples.mean() == pytest.approx(2.0, abs=0.003)
    assert samples.std() == pytest.approx(expected, rel=0.1)
    assert samples.min() >= spec.min_range and samples.max() <= spec.max_range


def test_parse_specs_from_urdf(urdf_default):
    specs = {s.name: s for s in parse_range_sensors(urdf_default)}
    assert len(specs) == 8
    for side in ('front', 'rear', 'left', 'right'):
        tof, us = specs[f'tof_{side}'], specs[f'ultrasonic_{side}']
        assert tof.frame_id == f'{side}_tof_link'
        assert us.frame_id == f'{side}_ultrasonic_link'
        assert tof.range_topic == f'/range/tof_{side}'
        assert (tof.min_range, tof.max_range) == (0.03, 2.0)
        assert (us.min_range, us.max_range) == (0.02, 4.0)
        assert math.degrees(2 * tof.half_fov) == pytest.approx(25, abs=0.1)
        assert math.degrees(2 * us.half_fov) == pytest.approx(30, abs=0.1)
        assert tof.mount_z == pytest.approx(0.18, abs=1e-6)
        assert us.mount_z == pytest.approx(0.11, abs=1e-6)


def test_range_sensors_can_be_disabled():
    assert parse_range_sensors(expand_xacro('range_sensors:=false')) == []
