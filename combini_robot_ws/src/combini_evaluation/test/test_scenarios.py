"""Every shipped scenario must load, reference real destinations, have a
generated world, and never place a customer inside a fixture."""
import json
from pathlib import Path

import pytest

from combini_evaluation.geometry import box_polygon, point_polygon_distance
from combini_evaluation.scenario import (
    PEDESTRIAN_RADIUS, list_scenarios, load_scenario, validate_scenario)

SIM = Path(__file__).resolve().parents[2] / "combini_simulation"
NAMES = sorted(p.stem for p in (SIM / "config/scenarios").glob("*.yaml"))


def test_suite_size():
    assert len(NAMES) >= 8
    assert set(NAMES) <= set(list_scenarios(include_demos=True))
    # interactive demos never enter the benchmark's "all"
    assert list_scenarios() == [n for n in list_scenarios(include_demos=True) if not n.startswith("demo_")]
    assert len(list_scenarios()) >= 8


@pytest.mark.parametrize("name", NAMES)
def test_scenario_is_consistent(name):
    spec = load_scenario(SIM / "config/scenarios" / f"{name}.yaml")
    assert spec["name"] == name and spec["description"] and spec["hypothesis"]
    world = SIM / "worlds/scenarios" / f"{name}.world"
    semantic = json.loads(world.with_name(f"{name}_semantic.json").read_text())
    assert semantic["layout"] == spec["layout"]
    for task in spec["tasks"]:
        assert task["destination"] in semantic["destinations"]
    text = world.read_text()
    for ped in spec["pedestrians"]:
        assert f'name="ped_{ped["name"]}"' in text
    for obstacle in spec["static_obstacles"]:
        assert f'name="obstacle_{obstacle["name"]}"' in text
    boxes = [box_polygon(b) for b in semantic["collision_boxes"]
             if not b["model"].startswith("obstacle_")]
    for ped in spec["pedestrians"]:
        for point in ped["waypoints"]:
            gap = min(point_polygon_distance(point, b) for b in boxes)
            assert gap >= PEDESTRIAN_RADIUS, (name, ped["name"], point, gap)


def test_validation_errors():
    good = {"name": "x", "layout": "combini_store", "tasks": [{"destination": "atm"}]}
    assert validate_scenario(good)["sensor_config"] == "lidar"
    for bad in ({**good, "sensor_config": "radar"},
                {**good, "tasks": []},
                {**good, "pedestrians": [{"name": "a", "behavior": "fly", "waypoints": [[0, 0], [1, 1]]}]},
                {**good, "pedestrians": [{"name": "a", "waypoints": [[0, 0]]}]}):
        with pytest.raises(ValueError):
            validate_scenario(bad)
