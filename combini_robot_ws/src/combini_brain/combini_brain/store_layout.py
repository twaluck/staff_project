"""Load store layout specs and convert between the world and odom frames.

A layout YAML (combini_simulation/config/layouts/<name>.yaml) is the single
source of truth for fixtures, guidance destinations and the lane graph. The
Gazebo world, ground-truth maps, route planner and evaluation markers are all
derived from it.

Frames:
  world -- Gazebo world frame of the generated store.
  odom  -- entrance-relative frame of the robot at its spawn pose. For the
           default spawn (0, -7, +90 deg): odom_x = world_y + 7,
           odom_y = -world_x, odom_yaw = world_yaw - 90 deg.
"""
import math
import os
from pathlib import Path

import yaml

DEFAULT_LAYOUT = "combini_store"
LAYOUT_ENV = "COMBINI_LAYOUT"
FACINGS = ("+x", "-x", "+y", "-y")
_REQUIRED = ("name", "world_name", "spawn", "walls", "fixtures", "destinations", "lanes")
_DESTINATION_KEYS = ("x", "y", "yaw", "name_ja", "name_en", "fixture")


def layout_dirs():
    """Directories searched for <name>.yaml: installed share dir, then source tree."""
    dirs = []
    try:
        from ament_index_python.packages import get_package_share_directory
        dirs.append(Path(get_package_share_directory("combini_simulation")) / "config/layouts")
    except Exception:  # not sourced, or ament_index unavailable (plain pytest)
        pass
    # src/combini_brain/combini_brain/store_layout.py -> src/combini_simulation/...
    dirs.append(Path(__file__).resolve().parents[2] / "combini_simulation/config/layouts")
    return dirs


def layout_path(name_or_path=None):
    """Resolve a layout name (or a path to a YAML file) to an existing file."""
    name_or_path = name_or_path or os.environ.get(LAYOUT_ENV) or DEFAULT_LAYOUT
    candidate = Path(name_or_path)
    if candidate.suffix in (".yaml", ".yml") or candidate.is_file():
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"layout file not found: {candidate}")
    for directory in layout_dirs():
        path = directory / f"{name_or_path}.yaml"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"layout '{name_or_path}' not found in: " + ", ".join(map(str, layout_dirs())))


def list_layouts():
    """Names of all layouts found in the search directories."""
    names = set()
    for directory in layout_dirs():
        if directory.is_dir():
            names.update(p.stem for p in directory.glob("*.yaml"))
    return sorted(names)


def load_layout(name_or_path=None):
    """Load and validate a layout. Default: $COMBINI_LAYOUT or 'combini_store'."""
    path = layout_path(name_or_path)
    with open(path, encoding="utf-8") as stream:
        layout = yaml.safe_load(stream)
    validate_layout(layout, source=str(path))
    layout["_path"] = str(path)
    return layout


def validate_layout(layout, source="layout"):
    """Raise ValueError if the layout violates the schema documented in README.md."""
    def fail(message):
        raise ValueError(f"{source}: {message}")

    if not isinstance(layout, dict):
        fail("top level must be a mapping")
    for key in _REQUIRED:
        if key not in layout:
            fail(f"missing key '{key}'")
    spawn = layout["spawn"]
    for key in ("x", "y", "yaw"):
        if not isinstance(spawn.get(key), (int, float)):
            fail(f"spawn.{key} must be a number")
    names = set()
    for fixture in layout["fixtures"]:
        name = fixture.get("name")
        if not name or name in names:
            fail(f"fixture names must be unique and non-empty: {name!r}")
        names.add(name)
        if fixture.get("facing") not in FACINGS:
            fail(f"fixture {name}: facing must be one of {FACINGS}")
        pose, size = fixture.get("pose"), fixture.get("size")
        if not (isinstance(pose, list) and len(pose) == 3):
            fail(f"fixture {name}: pose must be [x, y, yaw]")
        if pose[2] != 0:
            fail(f"fixture {name}: pose yaw must be 0 (use 'facing'); "
                 "collision geometry must stay axis-aligned")
        if not (isinstance(size, list) and len(size) == 3 and all(v > 0 for v in size)):
            fail(f"fixture {name}: size must be [sx, sy, sz] > 0")
    destinations = layout["destinations"]
    if not destinations:
        fail("at least one destination is required")
    for key, goal in destinations.items():
        for field in _DESTINATION_KEYS:
            if field not in goal:
                fail(f"destination {key}: missing '{field}'")
        if not all(isinstance(goal[f], (int, float)) and math.isfinite(goal[f])
                   for f in ("x", "y", "yaw")):
            fail(f"destination {key}: x, y, yaw must be finite numbers")
        if goal["fixture"] is not None and goal["fixture"] not in names:
            fail(f"destination {key}: unknown fixture {goal['fixture']!r}")
    aisle = layout["lanes"].get("aisle")
    if not aisle or not all(isinstance(aisle.get(k), (int, float)) for k in ("y", "x_min", "x_max")):
        fail("lanes.aisle needs numeric y, x_min, x_max")
    for key, goal in destinations.items():
        if not aisle["x_min"] - 1e-9 <= goal["x"] <= aisle["x_max"] + 1e-9:
            fail(f"destination {key}: x outside the centre aisle range")


def _cos_sin(angle):
    """cos/sin that are exact for multiples of 90 degrees (keeps +7.0 offsets exact)."""
    quarter = angle / (math.pi / 2)
    nearest = round(quarter)
    if abs(quarter - nearest) < 1e-12:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[nearest % 4]
    return math.cos(angle), math.sin(angle)


def _normalise(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _spawn(spawn):
    if spawn is None:
        spawn = load_layout()["spawn"]
    elif "spawn" in spawn:  # a whole layout was passed
        spawn = spawn["spawn"]
    return spawn["x"], spawn["y"], spawn["yaw"]


def world_to_odom(x, y, yaw=0.0, spawn=None):
    """World pose -> entrance-relative odom pose. `spawn` is {x,y,yaw} or a layout."""
    sx, sy, syaw = _spawn(spawn)
    c, s = _cos_sin(syaw)
    dx, dy = x - sx, y - sy
    return c * dx + s * dy, -s * dx + c * dy, _normalise(yaw - syaw)


def odom_to_world(x, y, yaw=0.0, spawn=None):
    """Entrance-relative odom pose -> world pose. Inverse of world_to_odom."""
    sx, sy, syaw = _spawn(spawn)
    c, s = _cos_sin(syaw)
    return sx + c * x - s * y, sy + s * x + c * y, _normalise(yaw + syaw)
