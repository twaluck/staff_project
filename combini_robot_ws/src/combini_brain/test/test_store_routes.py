"""Route regressions against the collision geometry of every shipped Gazebo store.

The clearance check used to read only worlds/store.world with a hard-coded
"+7" frame offset. It now runs for every layout in
combini_simulation/config/layouts (world file from the layout's
`world_file`), converting odom stops to the world with the layout's spawn.
For the default layout the checked geometry and stops are unchanged.
"""
import itertools
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from combini_brain.store_layout import list_layouts, load_layout, odom_to_world
from combini_brain.store_routes import (
    DESTINATIONS, POSITION_TOLERANCE, destinations_from_layout, plan_route,
)


WORLDS = Path(__file__).resolve().parents[2] / "combini_simulation/worlds"
WORLD = WORLDS / "store.world"
ROBOT_HALF_WIDTH, CLEARANCE_MARGIN = 0.36, 0.18
# Bridge controller constants (bridge_node._drive_to / _obstacle_ahead).
LIDAR_FORWARD, LIDAR_Z, STOP_RANGE, CONE = 0.12, 0.33, 0.65, 0.44
ALIGN_ENTRY = 0.10


def world_file(layout):
    return WORLDS / layout.get("world_file", f"{layout['name']}.world")


def collision_boxes(world=WORLD, with_z=False):
    def offset(node):
        x, y, z, roll, pitch, yaw = map(float, node.findtext("pose", "0 0 0 0 0 0").split())
        if (roll, pitch, yaw) != (0, 0, 0):
            raise AssertionError("Update the clearance test for rotated collision geometry")
        return x, y, z

    for model in ET.parse(world).findall("world/model"):
        for link in model.findall("link"):
            for collider in link.findall("collision"):
                if collider.find("geometry/plane") is not None:
                    continue  # floor
                sx, sy, sz = map(float, collider.findtext("geometry/box/size").split())
                x, y, z = map(sum, zip(offset(model), offset(link), offset(collider)))
                box = (x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2)
                if with_z:
                    box += (z - sz / 2, z + sz / 2)
                yield model.get("name"), box


def _ray_box(origin, direction, box):
    """Distance along a 2D ray to an axis-aligned box, or inf."""
    t0, t1 = 0.0, math.inf
    for o, d, lo, hi in ((origin[0], direction[0], box[0], box[1]),
                         (origin[1], direction[1], box[2], box[3])):
        if abs(d) < 1e-12:
            if not lo <= o <= hi:
                return math.inf
            continue
        a, b = sorted(((lo - o) / d, (hi - o) / d))
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return math.inf
    return t0


def route_segments(layout):
    """Every (start, end, is_final) odom segment of every named-pair route."""
    destinations = destinations_from_layout(layout)
    aisle = layout["lanes"]["aisle"]
    segments = set()
    for source, (name, target) in itertools.product(destinations.values(), destinations.items()):
        start = (source["x"], source["y"])
        stops = plan_route(*start, name, destinations, aisle)
        assert stops[-1] == (target["x"], target["y"])
        for index, end in enumerate(stops):
            segments.add((start, end, index == len(stops) - 1))
            start = end
    return destinations, segments


class StoreRouteTests(unittest.TestCase):
    def test_all_named_pairs_clear_fixtures(self):
        layouts = list_layouts()
        self.assertIn("combini_store", layouts)
        self.assertGreaterEqual(len(layouts), 3)
        for layout_name in layouts:
            layout = load_layout(layout_name)
            boxes = list(collision_boxes(world_file(layout)))
            self.assertTrue(boxes, layout_name)
            spawn = layout["spawn"]
            _, segments = route_segments(layout)
            for start, end, _ in segments:
                # Approved centreline segments are axis-aligned, so their
                # bounding intervals give the exact segment-to-rectangle distance.
                self.assertTrue(start[0] == end[0] or start[1] == end[1])
                (ax, ay, _), (bx, by, _) = (odom_to_world(*start, 0.0, spawn),
                                            odom_to_world(*end, 0.0, spawn))
                xmin, xmax = sorted((ax, bx))
                ymin, ymax = sorted((ay, by))
                for fixture, (left, right, bottom, top) in boxes:
                    dx = max(0, left - xmax, xmin - right)
                    dy = max(0, bottom - ymax, ymin - top)
                    with self.subTest(layout=layout_name, fixture=fixture, start=start, end=end):
                        self.assertGreater(math.hypot(dx, dy), ROBOT_HALF_WIDTH + CLEARANCE_MARGIN)

    def test_lidar_stop_cone_clear_before_each_stop(self):
        # The controller halts when the +-25 deg forward LiDAR cone sees a return
        # closer than 0.65 m while translating. It stops translating 0.18 m before
        # intermediate stops and enters alignment 0.10 m before the goal, so the
        # cone must be clear there, or the robot waits and finally blocks.
        for layout_name in list_layouts():
            layout = load_layout(layout_name)
            boxes = [b[:4] for _, b in collision_boxes(world_file(layout), with_z=True)
                     if b[4] <= LIDAR_Z <= b[5]]
            spawn = layout["spawn"]
            _, segments = route_segments(layout)
            for start, end, final in segments:
                (ax, ay, _), (bx, by, _) = (odom_to_world(*start, 0.0, spawn),
                                            odom_to_world(*end, 0.0, spawn))
                length = math.hypot(bx - ax, by - ay)
                stop = ALIGN_ENTRY if final else POSITION_TOLERANCE
                if length <= stop:
                    continue
                heading = math.atan2(by - ay, bx - ax)
                px = bx - math.cos(heading) * stop + math.cos(heading) * LIDAR_FORWARD
                py = by - math.sin(heading) * stop + math.sin(heading) * LIDAR_FORWARD
                nearest = min(
                    _ray_box((px, py), (math.cos(heading + a), math.sin(heading + a)), box)
                    for box in boxes for a in (i * CONE / 22 for i in range(-22, 23)))
                with self.subTest(layout=layout_name, start=start, end=end):
                    self.assertGreater(nearest, STOP_RANGE + 0.02)

    def test_destinations_are_shared_across_layouts(self):
        # Scenario task lists name destinations; every layout offers the same keys.
        for layout_name in list_layouts():
            self.assertEqual(set(destinations_from_layout(load_layout(layout_name))),
                             set(DESTINATIONS), layout_name)

    def test_atm_goal_leaves_room_for_lidar_stop_distance(self):
        # The ATM front face is world x=-7.15. Odom y points toward -world x.
        # The forward LiDAR is 0.12 m ahead of the base; the controller must
        # reach the 0.10 m alignment-entry circle before the 0.65 m stop.
        atm_y = DESTINATIONS["atm"]["y"]
        front_face = 7.15
        minimum_clearance = 0.12 + 0.65 + 0.10
        self.assertGreater(front_face - atm_y, minimum_clearance)

    def test_shelves_on_same_side_use_the_central_aisle(self):
        self.assertEqual(plan_route(7.2, -4.5, "noodle_shelf"),
                         [(7.2, 0.0), (11.2, 0.0), (11.2, -4.5)])

    def test_interrupted_request_rejoins_its_aisle(self):
        self.assertEqual(plan_route(7.22, -2.0, "cashier"),
                         [(7.2, 0.0), (0.3, 0.0), (0.3, -4.7)])

    def test_invalid_or_off_lane_start(self):
        for start in ((8, -5), (math.nan, 0), (0, math.inf)):
            with self.subTest(start=start), self.assertRaises(ValueError):
                plan_route(*start, "entrance")


if __name__ == "__main__":
    unittest.main()
