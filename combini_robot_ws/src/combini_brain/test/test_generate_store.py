"""Procedural store generator: determinism, legacy geometry, labels, maps, assets."""
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from combini_brain.store_layout import list_layouts, load_layout, odom_to_world, world_to_odom

SRC = Path(__file__).resolve().parents[2]
SIM = SRC / "combini_simulation"
MAPS = SRC / "combini_navigation/maps"
SCRIPT = SIM / "scripts/generate_store.py"
ASSETS = SIM / "models/combini_store_assets"

_spec = importlib.util.spec_from_file_location("generate_store", SCRIPT)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

# Collision boxes of the hand-written store.world before the generator
# (model, centre xyz, size xyz); the generated default world must keep them.
LEGACY_BOXES = sorted([
    ("wall_back", (0.0, 9.1, 1.6), (18.2, 0.2, 3.2)),
    ("wall_left", (-9.1, 0.0, 1.6), (0.2, 18.2, 3.2)),
    ("wall_right", (9.1, 0.0, 1.6), (0.2, 18.2, 3.2)),
    ("wall_front_left", (-5.25, -9.1, 1.6), (7.5, 0.2, 3.2)),
    ("wall_front_right", (5.25, -9.1, 1.6), (7.5, 0.2, 3.2)),
    ("shelf_left_front", (-5.0, 1.22, 0.75), (4.0, 0.06, 1.5)),
    ("shelf_left_front", (-5.0, 1.0, 0.28), (4.0, 0.45, 0.03)),
    ("shelf_left_front", (-5.0, 1.0, 0.78), (4.0, 0.45, 0.03)),
    ("shelf_left_front", (-5.0, 1.0, 1.28), (4.0, 0.45, 0.03)),
    ("shelf_left_back", (-5.0, 5.22, 0.75), (4.0, 0.06, 1.5)),
    ("shelf_left_back", (-5.0, 5.0, 0.28), (4.0, 0.45, 0.03)),
    ("shelf_left_back", (-5.0, 5.0, 0.78), (4.0, 0.45, 0.03)),
    ("shelf_left_back", (-5.0, 5.0, 1.28), (4.0, 0.45, 0.03)),
    ("shelf_right_front", (5.0, 0.78, 0.75), (4.0, 0.06, 1.5)),
    ("shelf_right_front", (5.0, 1.0, 0.28), (4.0, 0.45, 0.03)),
    ("shelf_right_front", (5.0, 1.0, 0.78), (4.0, 0.45, 0.03)),
    ("shelf_right_front", (5.0, 1.0, 1.28), (4.0, 0.45, 0.03)),
    ("shelf_right_back", (5.0, 4.78, 0.75), (4.0, 0.06, 1.5)),
    ("shelf_right_back", (5.0, 5.0, 0.28), (4.0, 0.45, 0.03)),
    ("shelf_right_back", (5.0, 5.0, 0.78), (4.0, 0.45, 0.03)),
    ("shelf_right_back", (5.0, 5.0, 1.28), (4.0, 0.45, 0.03)),
    ("fridge_1", (-6.5, 8.45, 0.95), (0.85, 0.7, 1.9)),
    ("fridge_2", (-5.5, 8.45, 0.95), (0.85, 0.7, 1.9)),
    ("fridge_3", (-4.5, 8.45, 0.95), (0.85, 0.7, 1.9)),
    ("fridge_4", (-3.5, 8.45, 0.95), (0.85, 0.7, 1.9)),
    ("cashier_counter", (6.5, -6.5, 0.45), (2.2, 0.8, 0.9)),
    ("atm", (-7.5, -6.5, 0.8), (0.7, 0.5, 1.6)),
    ("hot_counter", (-7.5, 2.0, 0.45), (0.7, 1.8, 0.9)),
    ("magazine_rack", (8.6, 3.0, 0.8), (0.12, 3.0, 1.6)),
])


def world_boxes(path):
    """(model, centre, size) of every box collision in a world file."""
    def pose(node):
        return [float(v) for v in node.findtext("pose", "0 0 0 0 0 0").split()][:3]
    out = []
    for model in ET.parse(path).findall("world/model"):
        for link in model.findall("link"):
            for col in link.findall("collision"):
                if col.find("geometry/box") is None:
                    continue
                size = tuple(float(v) for v in col.findtext("geometry/box/size").split())
                centre = tuple(round(a + b + c, 6) for a, b, c in zip(pose(model), pose(link), pose(col)))
                out.append((model.get("name"), centre, size))
    return sorted(out)


def world_path(layout):
    return SIM / "worlds" / layout.get("world_file", f"{layout['name']}.world")


def read_pgm(path):
    data = Path(path).read_bytes()
    header, rest = data.split(b"\n", 3)[:3], data.split(b"\n", 3)[3]
    width, height = map(int, header[1].split())
    return width, height, [rest[r * width:(r + 1) * width] for r in range(height)]


def read_map_yaml(path):
    meta = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line and not line.startswith("#"):
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    origin = [float(v) for v in meta["origin"].strip("[]").split(",")]
    return float(meta["resolution"]), origin


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layouts = {name: load_layout(name) for name in list_layouts()}
        cls.worlds = {name: gen.build_world(layout) for name, layout in cls.layouts.items()}

    def test_same_input_gives_byte_identical_output(self):
        # Two CLI runs: world and map bytes must match, and the shared asset
        # library (the committed one) must not need a single rewrite.
        with tempfile.TemporaryDirectory() as tmp:
            outputs = []
            for run in ("a", "b"):
                out = Path(tmp) / run
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--layout", "combini_compact",
                     "--world-out", str(out / "w.world"), "--map-out", str(out / "m"),
                     "--assets-dir", str(ASSETS.parent)],
                    check=True, capture_output=True, text=True)
                self.assertIn("(0 asset files updated)", result.stdout)
                outputs.append({p.name: p.read_bytes() for p in sorted(out.iterdir())})
            self.assertEqual(outputs[0], outputs[1])
        # in-process: assets are rebuilt identically as well
        again = gen.build_world(self.layouts["combini_wide_l"])
        first = self.worlds["combini_wide_l"]
        self.assertEqual(gen.world_sdf(again), gen.world_sdf(first))
        for name, mesh in first.meshes.items():
            self.assertEqual(again.meshes[name].obj(name), mesh.obj(name), name)
        for name, canvas in first.textures.items():
            self.assertEqual(again.textures[name].png(), canvas.png(), name)

    def test_default_layout_keeps_legacy_collision_boxes(self):
        boxes = world_boxes(world_path(self.layouts["combini_store"]))
        self.assertEqual(len(boxes), len(LEGACY_BOXES))
        for (name, centre, size), (lname, lcentre, lsize) in zip(boxes, LEGACY_BOXES):
            self.assertEqual(name, lname)
            for a, b in zip(centre + size, lcentre + lsize):
                self.assertAlmostEqual(a, b, places=6, msg=name)

    def test_committed_worlds_maps_and_assets_are_up_to_date(self):
        # The repository must contain exactly what the generator produces.
        for name, world in self.worlds.items():
            layout = self.layouts[name]
            self.assertEqual(world_path(layout).read_bytes(), gen.world_sdf(world),
                             f"regenerate {world_path(layout).name}")
            pgm, meta = gen.map_files(world, MAPS / f"{name}_gt")
            self.assertEqual((MAPS / f"{name}_gt.pgm").read_bytes(), pgm, name)
            self.assertEqual((MAPS / f"{name}_gt.yaml").read_bytes(), meta, name)
            self.assertEqual((MAPS / f"{name}_gt_semantic.json").read_bytes(),
                             gen.semantic_json(world), name)
            for mesh, data in world.meshes.items():
                self.assertEqual((ASSETS / "meshes" / f"{mesh}.obj").read_bytes(), data.obj(mesh), mesh)
            for tex, canvas in world.textures.items():
                self.assertEqual((ASSETS / "materials/textures" / tex).read_bytes(), canvas.png(), tex)

    def test_every_product_visual_carries_its_semantic_label(self):
        valid = set(gen.LABELS.values())
        for name, layout in self.layouts.items():
            root = ET.parse(world_path(layout)).getroot()
            seen = set()
            for model in root.iter("model"):
                mname = model.get("name")
                if mname.endswith("__products"):
                    for visual in model.iter("visual"):
                        label = visual.findtext("plugin/label")
                        category = re.match(r"L\d+_(?:g\d+_)?(.+?)(?:_\d+)?$", visual.get("name")).group(1)
                        self.assertEqual(int(label), gen.LABELS[category], (name, visual.get("name")))
                        seen.add(category)
                elif any(f["name"] == mname for f in layout["fixtures"]):
                    self.assertEqual(model.findtext("plugin/label"), str(gen.LABELS["fixture"]), mname)
            for plugin in root.iter("plugin"):
                if plugin.get("name") == "gz::sim::systems::Label":
                    self.assertIn(int(plugin.findtext("label")), valid)
            expected = {c for f in layout["fixtures"]
                        for c in (f.get("category") if isinstance(f.get("category"), list)
                                  else [f.get("category")]) if c}
            self.assertEqual(seen, expected, name)

    def test_product_display_model_is_labelled(self):
        root = ET.parse(SIM / "models/combini_product_display/model.sdf").getroot()
        labels = {}
        for link in root.iter("link"):
            for visual in link.iter("visual"):
                label = visual.findtext("plugin/label")
                self.assertIsNotNone(label, (link.get("name"), visual.get("name")))
                labels.setdefault(re.sub(r"_\d+$", "", link.get("name")), set()).add(int(label))
        for prefix, label in (("onigiri", 1), ("bento", 2), ("milk_carton", 7), ("water_bottle", 8)):
            self.assertEqual(labels[prefix], {label}, prefix)

    def test_referenced_assets_exist(self):
        for name, layout in self.layouts.items():
            text = world_path(layout).read_text()
            for uri in set(re.findall(r"model://combini_store_assets/([^<]+)<", text)):
                self.assertTrue((ASSETS / uri).is_file(), uri)

    def test_lidar_plane_visuals_stay_inside_collision_footprints(self):
        for name, world in self.worlds.items():
            self.assertEqual(gen.lidar_band_violations(world), [], name)

    def test_ground_truth_map_matches_collision_boxes(self):
        rng = random.Random(3)
        for name, layout in self.layouts.items():
            width, height, rows = read_pgm(MAPS / f"{name}_gt.pgm")
            res, (ox, oy, _) = read_map_yaml(MAPS / f"{name}_gt.yaml")
            self.assertEqual(res, 0.05)
            spawn = layout["spawn"]
            boxes = [(c, s) for _, c, s in world_boxes(world_path(layout))]

            def cell(x, y):
                i, j = int((x - ox) / res), int((y - oy) / res)
                return rows[height - 1 - j][i]

            def clearance(wx, wy):
                return min(math.hypot(max(0, abs(wx - c[0]) - s[0] / 2), max(0, abs(wy - c[1]) - s[1] / 2))
                           for c, s in boxes)

            for c, s in boxes:   # box centres and corners (inset) are occupied
                for fx, fy in ((0, 0), (-0.45, -0.45), (0.45, 0.45), (-0.45, 0.45), (0.45, -0.45)):
                    wx, wy = c[0] + fx * s[0], c[1] + fy * s[1]
                    self.assertEqual(cell(*world_to_odom(wx, wy, 0.0, spawn)[:2]), 0, (name, c))
            free = 0
            for _ in range(3000):   # points well away from every box are free
                ox_, oy_ = ox + rng.uniform(0.1, width * res - 0.1), oy + rng.uniform(0.1, height * res - 0.1)
                wx, wy, _ = odom_to_world(ox_, oy_, 0.0, spawn)
                if clearance(wx, wy) > 2 * res:
                    self.assertEqual(cell(ox_, oy_), 254, (name, wx, wy))
                    free += 1
            self.assertGreater(free, 1000)
            occupied = sum(row.count(0) for row in rows)
            self.assertGreater(occupied, 0)

    def test_every_destination_is_reachable_and_free_in_the_map(self):
        from combini_brain.store_routes import destinations_from_layout, plan_route
        for name, layout in self.layouts.items():
            width, height, rows = read_pgm(MAPS / f"{name}_gt.pgm")
            res, (ox, oy, _) = read_map_yaml(MAPS / f"{name}_gt.yaml")
            dests = destinations_from_layout(layout)
            for key, goal in dests.items():
                stops = plan_route(0.0, 0.0, key, dests, layout["lanes"]["aisle"])
                self.assertEqual(stops[-1], (goal["x"], goal["y"]))
                # a 0.30 m disc (robot footprint) around the stop is free space
                for k in range(36):
                    for r in (0.0, 0.15, 0.30):
                        x = goal["x"] + r * math.cos(k * math.pi / 18)
                        y = goal["y"] + r * math.sin(k * math.pi / 18)
                        i, j = int((x - ox) / res), int((y - oy) / res)
                        self.assertEqual(rows[height - 1 - j][i], 254, (name, key))

    def test_semantic_json_frames_agree(self):
        for name, layout in self.layouts.items():
            data = json.loads((MAPS / f"{name}_gt_semantic.json").read_text())
            self.assertEqual(data["labels"], gen.LABELS)
            for key, goal in data["destinations"].items():
                wx, wy, _ = odom_to_world(*goal["odom"], layout["spawn"])
                self.assertAlmostEqual(goal["world"][0], wx, places=3)
                self.assertAlmostEqual(goal["world"][1], wy, places=3)

    def test_generator_transform_matches_store_layout(self):
        rng = random.Random(11)
        for _ in range(200):
            spawn = {"x": rng.uniform(-3, 3), "y": rng.uniform(-9, 0),
                     "yaw": rng.choice([math.pi / 2, rng.uniform(-3, 3)])}
            x, y, yaw = rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-3, 3)
            self.assertEqual(gen.world_to_odom(x, y, yaw, spawn), world_to_odom(x, y, yaw, spawn))
            self.assertEqual(gen.odom_to_world(x, y, yaw, spawn), odom_to_world(x, y, yaw, spawn))

    def test_scenario_adds_obstacles_and_optional_pedestrians(self):
        scenario = {"name": "t", "layout": "combini_store",
                    "static_obstacles": [{"name": "box", "pose": [2.0, -3.0, 0.0], "size": [0.5, 0.4, 0.6]}],
                    "pedestrians": [{"name": "p1", "waypoints": [[1.0, -2.0], [1.0, 2.0]], "speed": 1.0}]}
        layout = self.layouts["combini_store"]
        world = gen.build_world(layout, scenario)
        sdf = gen.world_sdf(world).decode()
        self.assertIn('<model name="obstacle_box">', sdf)
        self.assertNotIn("ped_p1", sdf)
        grid, ox, oy, width, height = gen.occupancy_grid(world)
        x, y, _ = world_to_odom(2.0, -3.0, 0.0, layout["spawn"])
        self.assertEqual(grid[height - 1 - int((y - oy) / 0.05)][int((x - ox) / 0.05)], 0)
        with_peds = gen.world_sdf(gen.build_world(layout, scenario, pedestrians=True)).decode()
        self.assertIn('<model name="ped_p1">', with_peds)
        ped = ET.fromstring(with_peds.split("-->", 1)[1]).find(".//model[@name='ped_p1']")
        self.assertEqual(ped.findtext("plugin/label"), str(gen.LABELS["person"]))

    def test_worlds_are_valid_sdf(self):
        gz = shutil.which("gz") or "/opt/ros/jazzy/opt/gz_tools_vendor/bin/gz"
        if not os.access(gz, os.X_OK):
            self.skipTest("gz CLI not available")
        env = dict(os.environ, SDF_PATH=str(SIM / "models"), GZ_SIM_RESOURCE_PATH=str(SIM / "models"))
        for layout in self.layouts.values():
            result = subprocess.run([gz, "sdf", "-k", str(world_path(layout))], env=env,
                                    capture_output=True, text=True, timeout=120)
            self.assertIn("Valid", result.stdout, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
