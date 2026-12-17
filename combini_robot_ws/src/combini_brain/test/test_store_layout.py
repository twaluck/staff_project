"""Layout loader, frame transforms and the legacy default-store numbers."""
import copy
import math
import random
import unittest
from types import SimpleNamespace

from combini_brain import store_layout
from combini_brain.store_layout import (
    list_layouts, load_layout, odom_to_world, validate_layout, world_to_odom,
)
from combini_brain.store_routes import AISLE, DESTINATIONS, SPAWN

# store_routes.DESTINATIONS as it was hard-coded before the layout spec.
LEGACY_DESTINATIONS = {
    "bento_shelf": (7.2, -4.5, 0.0), "snack_shelf": (7.2, 4.5, 0.0),
    "candy_shelf": (11.2, 4.5, 0.0), "noodle_shelf": (11.2, -4.5, 0.0),
    "drink_fridge": (14.3, 5.0, 0.0), "hot_food_counter": (9.0, 6.3, math.pi / 2),
    "cashier": (0.3, -4.7, -math.pi / 2), "entrance": (0.0, 0.0, 0.0),
    "atm": (0.5, 6.1, math.pi / 2), "magazine_rack": (10.0, -7.5, -math.pi / 2),
}
LEGACY_NAMES = {
    "bento_shelf": "お弁当・おにぎりの棚", "snack_shelf": "お菓子・スナックの棚",
    "candy_shelf": "キャンディーの棚", "noodle_shelf": "カップ麺・麺類の棚",
    "drink_fridge": "飲み物の冷蔵棚", "hot_food_counter": "ホットスナックのケース",
    "cashier": "レジ", "entrance": "入口", "atm": "ATM", "magazine_rack": "雑誌コーナー",
}


class DefaultLayoutTests(unittest.TestCase):
    def test_destinations_identical_to_legacy_table(self):
        self.assertEqual(list(DESTINATIONS), list(LEGACY_DESTINATIONS))
        for key, (x, y, yaw) in LEGACY_DESTINATIONS.items():
            goal = DESTINATIONS[key]
            self.assertEqual((goal["x"], goal["y"], goal["yaw"]), (x, y, yaw), key)
            self.assertEqual(goal["name"], LEGACY_NAMES[key])

    def test_aisle_matches_legacy_planner(self):
        # Legacy plan_route projected onto y=0 for 0 <= x <= max destination x.
        self.assertEqual(AISLE, {"y": 0.0, "x_min": 0.0,
                                 "x_max": max(x for x, _, _ in LEGACY_DESTINATIONS.values())})

    def test_spawn_transform_is_the_legacy_plus_seven_offset_exactly(self):
        rng = random.Random(4)
        for _ in range(500):
            wx, wy, wyaw = rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-math.pi, math.pi)
            legacy_yaw = wyaw - math.pi / 2
            legacy = (wy + 7.0, -wx, math.atan2(math.sin(legacy_yaw), math.cos(legacy_yaw)))
            self.assertEqual(world_to_odom(wx, wy, wyaw, SPAWN), legacy)
            # evaluation_markers.world(): (-y, x - 7.0)
            ox, oy = rng.uniform(-2, 16), rng.uniform(-9, 9)
            self.assertEqual(odom_to_world(ox, oy, 0.0, SPAWN)[:2], (-oy, ox - 7.0))

    def test_bridge_pose_callback_uses_layout_transform(self):
        from combini_brain import bridge_node
        node = SimpleNamespace(_pose_received_at=None)
        yaw = 2.0  # world yaw of the robot
        pose = SimpleNamespace(name="combini_robot",
                               position=SimpleNamespace(x=1.25, y=-3.5, z=0.0),
                               orientation=SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2),
                                                           w=math.cos(yaw / 2)))
        saved = dict(bridge_node._pose)
        try:
            bridge_node.BridgeNode._pose_cb(node, SimpleNamespace(pose=[pose]))
            self.assertEqual((bridge_node._pose["x"], bridge_node._pose["y"]), (-3.5 + 7.0, -1.25))
            self.assertAlmostEqual(bridge_node._pose["yaw"], yaw - math.pi / 2, places=12)
            self.assertIsNotNone(node._pose_received_at)
        finally:
            bridge_node._pose.update(saved)


class LayoutSpecTests(unittest.TestCase):
    def test_all_layouts_load_and_share_the_world_name(self):
        names = list_layouts()
        self.assertTrue({"combini_store", "combini_compact", "combini_wide_l"} <= set(names))
        for name in names:
            layout = load_layout(name)
            self.assertEqual(layout["name"], name)
            self.assertEqual(layout["world_name"], "combini_store")

    def test_env_selects_layout(self):
        old = store_layout.os.environ.get(store_layout.LAYOUT_ENV)
        try:
            store_layout.os.environ[store_layout.LAYOUT_ENV] = "combini_compact"
            self.assertEqual(load_layout()["name"], "combini_compact")
        finally:
            if old is None:
                store_layout.os.environ.pop(store_layout.LAYOUT_ENV, None)
            else:
                store_layout.os.environ[store_layout.LAYOUT_ENV] = old

    def test_transforms_round_trip_for_arbitrary_spawn(self):
        rng = random.Random(7)
        for _ in range(200):
            spawn = {"x": rng.uniform(-5, 5), "y": rng.uniform(-5, 5), "yaw": rng.uniform(-3, 3)}
            x, y, yaw = rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-3, 3)
            back = odom_to_world(*world_to_odom(x, y, yaw, spawn), spawn)
            for a, b in zip(back, (x, y, yaw)):
                self.assertAlmostEqual(a, b, places=9)
        # the spawn itself is the odom origin
        self.assertEqual(world_to_odom(SPAWN["x"], SPAWN["y"], SPAWN["yaw"], SPAWN), (0.0, 0.0, 0.0))

    def test_validation_rejects_bad_specs(self):
        base = load_layout("combini_store")
        cases = {
            "rotated fixture": lambda l: l["fixtures"][0]["pose"].__setitem__(2, 0.3),
            "bad facing": lambda l: l["fixtures"][0].__setitem__("facing", "north"),
            "duplicate fixture": lambda l: l["fixtures"].append(copy.deepcopy(l["fixtures"][0])),
            "unknown fixture ref": lambda l: l["destinations"]["atm"].__setitem__("fixture", "nope"),
            "goal outside aisle": lambda l: l["destinations"]["atm"].__setitem__("x", 99.0),
            "missing key": lambda l: l.pop("lanes"),
        }
        for label, mutate in cases.items():
            layout = copy.deepcopy(base)
            mutate(layout)
            with self.subTest(label), self.assertRaises(ValueError):
                validate_layout(layout)


if __name__ == "__main__":
    unittest.main()
