import math

import pytest

from combini_evaluation.pedestrians import Pedestrian


def run(ped, seconds, dt=0.05, robot=lambda t: None):
    states = []
    for i in range(1, round(seconds / dt) + 1):   # integer steps: no float drift
        t = i * dt
        states.append(ped.step(t, dt, robot(t)))
    return states


def spec(**kw):
    base = {"name": "p", "behavior": "waypoint", "waypoints": [[0, 0], [4, 0]],
            "speed": 1.0, "jitter": 0.0}
    base.update(kw)
    return base


def test_once_walks_to_end_and_stops():
    states = run(Pedestrian(spec(mode="once")), 6.0)
    assert states[-1].state == "done"
    assert states[-1].x == pytest.approx(4.0)
    assert states[int(2.0 / 0.05) - 1].x == pytest.approx(2.0, abs=1e-6)


def test_pingpong_reverses():
    states = run(Pedestrian(spec(mode="pingpong")), 6.0)
    assert states[-1].x == pytest.approx(2.0, abs=1e-6)      # 4 m out, 2 m back
    assert math.cos(states[-1].yaw) == pytest.approx(-1.0)


def test_loop_closes_polygon():
    ped = Pedestrian(spec(mode="loop", waypoints=[[0, 0], [2, 0], [2, 2]]))
    assert ped.length == pytest.approx(4 + math.hypot(2, 2))
    states = run(ped, ped.length + 0.001, dt=0.001)
    assert (states[-1].x, states[-1].y) == pytest.approx((0, 0), abs=0.01)


def test_start_delay_and_velocity():
    states = run(Pedestrian(spec(mode="once", start_delay=1.0)), 2.0)
    assert states[int(0.9 / 0.05)].x == 0.0
    assert states[-1].vx == pytest.approx(1.0)


def test_cross_waits_for_robot_trigger():
    ped = Pedestrian(spec(behavior="cross", waypoints=[[-2, 0], [2, 0]], trigger_distance=2.0))
    far = run(ped, 3.0, robot=lambda t: (0, -5))
    assert all(s.state == "waiting" and s.x == -2 for s in far)
    near = run(ped, 5.0, robot=lambda t: (0, -1.5))
    assert near[-1].state == "done" and near[-1].x == pytest.approx(2.0)


def test_yielding_sidesteps_away_from_robot():
    ped = Pedestrian(spec(waypoints=[[0, 10], [0, -10]], mode="once", react_to_robot=True,
                          avoid_offset=0.8, speed=0.5))
    # The robot keeps 1.5 m ahead of the pedestrian, slightly to +x. Walking -y,
    # the pedestrian's left normal is +x, so the robot is on its left and it
    # sidesteps to -x (rate-limited to 0.6 m/s, reaching 0.8 m after ~1.3 s).
    states = run(ped, 4.0, robot=lambda t: (0.1, 10 - 0.5 * t - 1.5))
    assert states[-1].x == pytest.approx(-0.8, abs=1e-6)
    assert max(abs(b.x - a.x) for a, b in zip(states, states[1:])) <= 0.6 * 0.05 + 1e-9


def test_non_reacting_keeps_lane_without_contact_avoidance():
    # legacy model (benchmark v1/v2): a non-yielding customer ignores the robot
    states = run(Pedestrian(spec(waypoints=[[0, 10], [0, -10]], mode="once",
                                 contact_avoidance=False)), 4.0,
                 robot=lambda t: (0.1, 8.5))
    assert all(s.x == 0 for s in states)


def test_distracted_customer_never_walks_into_a_stopped_robot():
    from combini_evaluation.pedestrians import CONTACT_DISTANCE
    robot = (0.1, 5.0)                         # standing in the customer's lane
    states = run(Pedestrian(spec(waypoints=[[0, 10], [0, -10]], mode="once")), 30.0,
                 robot=lambda t: robot)
    assert min(math.dist((s.x, s.y), robot) for s in states) >= CONTACT_DISTANCE - 1e-9
    assert states[-1].y < -9.0                 # went round and carried on
    far = [s for s in states if s.y > 7.0]     # well before the robot: still in its lane
    assert all(abs(s.x) < 1e-9 for s in far)


def test_customer_pauses_when_it_cannot_get_past():
    # robot keeps "following" the customer's sidestep: the customer must stop, not overlap
    from combini_evaluation.pedestrians import CONTACT_DISTANCE
    ped = Pedestrian(spec(waypoints=[[0, 10], [0, -10]], mode="once", avoid_offset=0.0))
    states = run(ped, 20.0, robot=lambda t: (0.0, 5.0))
    assert min(math.dist((s.x, s.y), (0.0, 5.0)) for s in states) >= CONTACT_DISTANCE - 1e-9
    assert states[-1].state == "blocked"


def test_seed_determinism_and_variation():
    a = run(Pedestrian(spec(jitter=0.2), seed=1), 3.0)
    b = run(Pedestrian(spec(jitter=0.2), seed=1), 3.0)
    c = run(Pedestrian(spec(jitter=0.2), seed=2), 3.0)
    assert [(s.x, s.y) for s in a] == [(s.x, s.y) for s in b]
    assert [(s.x, s.y) for s in a] != [(s.x, s.y) for s in c]


def test_stand_sways_in_place():
    states = run(Pedestrian({"name": "s", "behavior": "stand", "waypoints": [[1, 2]]}), 20.0)
    assert all(math.dist((s.x, s.y), (1, 2)) <= 0.031 for s in states)
    assert {s.state for s in states} == {"standing"}


def test_hearing_the_chime_makes_a_distracted_customer_yield_early():
    from combini_evaluation.pedestrians import REACTION_S
    robot = (0.0, 5.0)

    def offset_at(y_robot_ahead, chime):
        ped = Pedestrian(spec(waypoints=[[0, 10], [0, -10]], mode="once"))
        states, t, dt = [], 0.0, 0.05
        for i in range(1, 200):
            t = i * dt
            if chime and i == 1:
                ped.step(t, dt, robot)
                ped.hear_chime(t, robot)
                continue
            states.append(ped.step(t, dt, robot))
        # lateral position when the customer is y_robot_ahead metres before the robot
        return min(states, key=lambda s: abs(s.y - (robot[1] + y_robot_ahead))).x

    assert offset_at(1.8, chime=False) == 0.0          # distracted: not yet noticed at 1.8 m
    assert abs(offset_at(1.8, chime=True)) > 0.05      # heard the chime: already stepping aside
    assert REACTION_S > 0


def test_browsing_customer_does_not_move_for_the_chime_and_far_ones_do_not_hear():
    stand = Pedestrian({"name": "s", "behavior": "stand", "waypoints": [[1, 1]]})
    stand.step(0.05, 0.05, (0, 0))
    assert stand.hear_chime(0.1, (0, 0)) is False
    walker = Pedestrian(spec(waypoints=[[0, 20], [0, 30]]))
    walker.step(0.05, 0.05, (0, 0))
    assert walker.hear_chime(0.1, (0, 0)) is False      # 20 m away
