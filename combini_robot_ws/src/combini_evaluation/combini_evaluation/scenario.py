"""Load and validate benchmark scenario specs (combini_simulation/config/scenarios).

A scenario names a store layout, the simulated customers and static
obstacles placed in it, the sensor configuration and an ordered list of
guidance tasks. See config/scenarios/README.md for the schema. Coordinates are
in the Gazebo world frame.
"""
from pathlib import Path

import yaml

BEHAVIORS = ("waypoint", "stand", "cross")
SENSOR_CONFIGS = ("lidar", "no_lidar")
PEDESTRIAN_RADIUS = 0.25   # m, disc used for clearance metrics (model is 0.44 x 0.28 m)

_PED_DEFAULTS = {
    "behavior": "waypoint", "speed": 1.0, "loop": False, "start_delay": 0.0,
    "trigger_distance": 2.5, "trigger_point": None, "react_to_robot": False,
    "avoid_offset": 0.7, "avoid_radius": 2.0, "jitter": 0.1,
}


def _share_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("combini_simulation"))
    except Exception:  # not sourced (plain pytest)
        return None


def simulation_dirs():
    """combini_simulation share dir (installed) then the source tree."""
    dirs = []
    share = _share_dir()
    if share is not None:
        dirs.append(share)
    # src/combini_evaluation/combini_evaluation/scenario.py -> src/combini_simulation
    dirs.append(Path(__file__).resolve().parents[2] / "combini_simulation")
    return dirs


def scenario_path(name_or_path):
    candidate = Path(name_or_path)
    if candidate.suffix in (".yaml", ".yml"):
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"scenario file not found: {candidate}")
    for base in simulation_dirs():
        path = base / "config/scenarios" / f"{name_or_path}.yaml"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"scenario '{name_or_path}' not found under "
                            + ", ".join(str(d / 'config/scenarios') for d in simulation_dirs()))


def list_scenarios(include_demos=False):
    """Scenario names; demo_* scenarios (interactive demos) only on request."""
    names = set()
    for base in simulation_dirs():
        names.update(p.stem for p in (base / "config/scenarios").glob("*.yaml"))
    return sorted(n for n in names if include_demos or not n.startswith("demo_"))


def scenario_world(name):
    """Pre-generated world (and semantic JSON) for a scenario."""
    for base in simulation_dirs():
        world = base / "worlds/scenarios" / f"{name}.world"
        if world.is_file():
            return world, world.with_name(f"{name}_semantic.json")
    raise FileNotFoundError(
        f"no generated world for scenario '{name}': run "
        "'src/combini_simulation/scripts/generate_store.py --all' and rebuild")


def load_scenario(name_or_path):
    path = scenario_path(name_or_path)
    with open(path, encoding="utf-8") as stream:
        spec = yaml.safe_load(stream) or {}
    return validate_scenario(spec, str(path))


def validate_scenario(spec, source="scenario"):
    for key in ("name", "layout", "tasks"):
        if key not in spec:
            raise ValueError(f"{source}: missing '{key}'")
    spec = dict(spec)
    spec.setdefault("description", "")
    spec.setdefault("hypothesis", "")
    spec.setdefault("seed", 0)
    spec.setdefault("sensor_config", "lidar")
    spec.setdefault("time_limit_s", 600.0)
    if spec["sensor_config"] not in SENSOR_CONFIGS:
        raise ValueError(f"{source}: sensor_config must be one of {SENSOR_CONFIGS}")
    peds, names = [], set()
    for raw in spec.get("pedestrians") or []:
        ped = {**_PED_DEFAULTS, **raw}
        if ped.get("name") in (None, "") or ped["name"] in names:
            raise ValueError(f"{source}: pedestrian names must be unique and non-empty")
        names.add(ped["name"])
        if ped["behavior"] not in BEHAVIORS:
            raise ValueError(f"{source}: pedestrian {ped['name']}: behavior must be one of {BEHAVIORS}")
        wps = [tuple(map(float, p)) for p in ped.get("waypoints") or []]
        need = 1 if ped["behavior"] == "stand" else 2
        if len(wps) < need or any(len(p) != 2 for p in wps):
            raise ValueError(f"{source}: pedestrian {ped['name']}: needs >= {need} [x, y] waypoints")
        if float(ped["speed"]) <= 0 and ped["behavior"] != "stand":
            raise ValueError(f"{source}: pedestrian {ped['name']}: speed must be > 0")
        ped["waypoints"] = wps
        peds.append(ped)
    spec["pedestrians"] = peds
    spec["static_obstacles"] = list(spec.get("static_obstacles") or [])
    tasks = []
    for raw in spec["tasks"] or []:
        if "destination" not in raw:
            raise ValueError(f"{source}: every task needs a destination")
        tasks.append({"timeout_s": 240.0, "arrival_say": "", **raw})
    if not tasks:
        raise ValueError(f"{source}: at least one task is required")
    spec["tasks"] = tasks
    return spec
