import math

import pytest

from combini_evaluation import geometry as g
from combini_evaluation import metrics as m


def test_rect_distances():
    a = g.rect_corners(0, 0, 0, 2, 2)
    b = g.rect_corners(5, 0, 0, 2, 2)
    assert g.polygon_distance(a, b) == pytest.approx(3.0)
    c = g.rect_corners(1.5, 0, math.pi / 4, 2, 2)
    assert g.polygon_distance(a, c) == 0.0                      # overlapping
    d = g.rect_corners(3 + math.sqrt(2), 0, math.pi / 4, 2, 2)  # corner pointing at a
    assert g.polygon_distance(a, d) == pytest.approx(2.0)


def test_point_and_pedestrian_clearance():
    robot = g.robot_polygon(0, 0, 0)                            # 0.46 x 0.57
    assert g.point_polygon_distance((1.23, 0), robot) == pytest.approx(1.0)
    assert g.point_polygon_distance((0, 0), robot) == 0.0
    assert g.pedestrian_clearance(robot, [(1.23, 0), (0, 3)], 0.25) == pytest.approx(0.75)
    assert g.pedestrian_clearance(robot, [(0.3, 0)], 0.25) == 0.0
    assert g.pedestrian_clearance(robot, [], 0.25) == math.inf


def test_fixture_clearance_uses_box_yaw():
    robot = g.robot_polygon(0, 0, math.pi / 2)                  # now 0.57 along x
    box = {"center": [1.285, 0, 0.5], "size": [1.0, 1.0, 1.0], "yaw": 0.0}
    assert g.fixture_clearance(robot, [g.box_polygon(box)]) == pytest.approx(0.5)


def test_count_entries_hysteresis():
    vals = [1, 0.25, 0.29, 0.31, 0.2, 0.5, 0.1]
    assert m.count_entries(vals, 0.3) == 2       # 0.31 is within hysteresis
    assert m.count_entries([1, 0, 0, 1, 0], 0.0, inclusive=True) == 2


def test_wilson():
    lo, hi = m.wilson_interval(8, 10)
    assert (lo, hi) == pytest.approx((0.4902, 0.9433), abs=1e-3)
    assert m.wilson_interval(0, 0)[0] != m.wilson_interval(0, 0)[0]   # nan


def samples_line(n=11, dt=1.0, speed=0.2, wait=()):
    return [{"t": i * dt, "x": i * dt * speed, "y": 0.0, "yaw": 0.0, "v_cmd": speed,
             "w_cmd": 0.0, "detail": "waiting_for_clearance" if i in wait else None,
             "ped_clearance": 1.0 - 0.09 * i, "fixture_clearance": 0.5} for i in range(n)]


def test_task_metrics_straight_line():
    r = m.task_metrics(samples_line(), goal=(2.0, 0.0, 0.0), outcome="arrived", reference_length=2.0)
    assert r["success"] and r["time_to_goal_s"] == 10
    assert r["path_length_m"] == pytest.approx(2.0)
    assert r["path_efficiency"] == pytest.approx(1.0) and r["spl"] == pytest.approx(1.0)
    assert r["min_ped_clearance_m"] == pytest.approx(0.1)
    assert r["ped_near_misses"] == 1 and r["ped_collisions"] == 0
    assert r["personal_space_s"] == pytest.approx(3.0)            # samples 7..10 below 0.45; the last opens no interval
    assert r["mean_speed"] == pytest.approx(0.2)


def test_task_metrics_failure_and_waits():
    s = samples_line(wait=(3, 4, 7))
    r = m.task_metrics(s, goal=(3.0, 0.0, 0.0), outcome="arrived", reference_length=3.0)
    assert not r["success"]                       # 1 m short of goal
    assert r["final_pos_error_m"] == pytest.approx(1.0)
    assert r["n_stops"] == 2 and r["wait_time_s"] == pytest.approx(3.0)
    assert r["spl"] == 0.0
    r = m.task_metrics(s, goal=(2.0, 0.0, math.radians(20)), outcome="arrived", reference_length=2.0)
    assert not r["success"] and r["final_yaw_error_deg"] == pytest.approx(20)
    r = m.task_metrics([], goal=(0, 0, 0), outcome="rejected", reference_length=None)
    assert r["success"] is False and r["n_samples"] == 0
