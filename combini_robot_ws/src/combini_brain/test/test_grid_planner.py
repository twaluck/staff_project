import math

import pytest

from combini_brain.grid_planner import LETHAL, GridPlanner, scan_to_points
from combini_brain.store_layout import list_layouts, load_layout


def _clearance(planner, path, start, obstacles=()):
    """Smallest obstacle distance sampled along start -> path."""
    dist = planner.distance_field(planner.occupancy(obstacles))
    lowest, prev = math.inf, start
    for point in path:
        n = int(math.dist(prev, point) / 0.05) + 1
        for k in range(n + 1):
            x = prev[0] + (point[0] - prev[0]) * k / n
            y = prev[1] + (point[1] - prev[1]) * k / n
            lowest = min(lowest, float(dist[planner.cell(x, y)]))
        prev = point
    return lowest


@pytest.fixture(scope="module")
def store():
    return GridPlanner(load_layout("combini_store"))


def test_free_route_is_direct_and_clear(store):
    path = store.plan((0.0, -6.0), (4.5, 0.2))
    assert path[-1] == (4.5, 0.2) and len(path) <= 3
    assert _clearance(store, path[:-1], (0.0, -6.0)) >= LETHAL


def test_detours_around_a_box_in_the_aisle(store):
    # the s02 box: 0.5 x 0.4 m at world (0, -2), seen as its outline
    box = [(x / 20, y) for x in range(-5, 6) for y in (-2.2, -1.8)] + \
          [(x, y / 20) for x in (-0.25, 0.25) for y in range(-44, -35)]
    start, goal = (0.0, -2.9), (0.0, 1.0 - 1.6)   # straight ahead, past the box
    path = store.plan(start, goal, box)
    assert path is not None and path[-1] == goal
    assert len(path) >= 2                          # had to leave the straight line
    assert _clearance(store, path[:-1], start, box) >= LETHAL - 1e-9


def test_takes_another_route_when_the_aisle_is_blocked(store):
    wall = [(x / 10, -2.0) for x in range(-30, 31)]   # customers/boxes across the aisle
    path = store.plan((0.0, -2.9), (-4.5, 0.2), wall)
    assert path is not None
    assert min(p[0] for p in path) < -3.0            # went round the end of the blockage


def test_no_path_when_fully_enclosed(store):
    ring = [(0.6 * math.cos(a / 20 * 2 * math.pi), -2.9 + 0.6 * math.sin(a / 20 * 2 * math.pi))
            for a in range(20)]
    assert store.plan((0.0, -2.9), (4.5, 0.2), ring) is None


@pytest.mark.parametrize("name", list_layouts())
def test_every_destination_reachable_from_spawn(name):
    from combini_brain.store_layout import odom_to_world
    layout = load_layout(name)
    planner = GridPlanner(layout)
    spawn = (layout["spawn"]["x"], layout["spawn"]["y"])
    for key, goal in layout["destinations"].items():
        gx, gy, _ = odom_to_world(goal["x"], goal["y"], goal["yaw"], layout)
        assert planner.plan(spawn, (gx, gy)) is not None, f"{name}: {key} unreachable"


def test_scan_to_points_uses_pose_and_lidar_offset():
    # robot at (1, 2) facing +y; one return straight ahead at 1 m
    pts = scan_to_points(1.0, 2.0, math.pi / 2, 0.0, 0.1, [1.0, math.inf, 5.0], 10.0)
    assert len(pts) == 1                       # inf dropped, 5 m beyond max_range
    x, y = pts[0]
    assert abs(x - 1.0) < 1e-9 and abs(y - (2.0 + 0.12 + 1.0)) < 1e-9


def test_replanned_paths_end_on_the_surveyed_approach():
    from combini_brain.bridge_node import APPROACH_M, BridgeNode
    from combini_brain.store_routes import DESTINATIONS
    bento = DESTINATIONS["bento_shelf"]
    ax, ay = BridgeNode._approach_point((bento["x"], bento["y"]))
    assert ax == bento["x"] and abs(abs(ay - bento["y"]) - APPROACH_M) < 1e-9
    assert abs(ay) < abs(bento["y"])                      # between the aisle and the goal
    entrance = DESTINATIONS["entrance"]
    assert BridgeNode._approach_point((entrance["x"], entrance["y"])) is None


def test_replan_safety_stop_ignores_known_shelves_but_not_new_obstacles():
    import threading
    from types import SimpleNamespace
    import combini_brain.bridge_node as b
    from combini_brain.store_layout import world_to_odom
    from combini_brain.store_routes import LAYOUT, SPAWN

    node = b.BridgeNode.__new__(b.BridgeNode)
    node._planner = GridPlanner(LAYOUT)
    node._scan_lock = threading.Lock()
    node._scan_received_at = node._clear_since = None

    def front(world_xy, distance):
        x, y, yaw = world_to_odom(world_xy[0], world_xy[1], math.pi / 2, SPAWN)   # facing +y
        b._pose.update(x=x, y=y, yaw=yaw)
        scan = SimpleNamespace(angle_min=-0.1, angle_increment=0.1, ranges=[distance] * 3,
                               range_max=10.0)
        b.BridgeNode._scan_cb(node, scan)
        return node._obstacle_ahead()

    # at the bento stop the shelf face (y = 0.775) is 0.455 m ahead of the LiDAR
    assert front((4.5, 0.2), 0.455) is False
    # the same range in the open centre aisle is an unknown obstacle
    assert front((0.0, -3.0), 0.455) is True
    # anything closer than HARD_STOP_M stops the robot, known or not
    assert front((4.5, 0.2), 0.25) is True
