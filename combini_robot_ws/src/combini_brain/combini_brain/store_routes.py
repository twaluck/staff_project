"""Surveyed guidance lanes, derived from the active store layout.

The layout (combini_simulation/config/layouts/<name>.yaml, selected with
$COMBINI_LAYOUT, default 'combini_store') defines the named stops and the
centre aisle. Routes follow the centre aisle and one lateral approach from
the aisle to each named stop; positions between lanes are unknown.
"""
import math

from combini_brain.store_layout import load_layout

LAYOUT = load_layout()
SPAWN = LAYOUT["spawn"]


def destinations_from_layout(layout):
    """Named stops in the entrance-relative odom frame (x, y, yaw, name...)."""
    return {
        key: {"x": float(goal["x"]), "y": float(goal["y"]), "yaw": float(goal["yaw"]),
              "name": goal["name_ja"], "name_en": goal["name_en"], "fixture": goal["fixture"]}
        for key, goal in layout["destinations"].items()
    }


# The bridge deliberately accepts names, not arbitrary coordinates, from HTTP.
DESTINATIONS = destinations_from_layout(LAYOUT)
AISLE = {key: float(LAYOUT["lanes"]["aisle"][key]) for key in ("y", "x_min", "x_max")}

REJOIN_TOLERANCE = 0.36
POSITION_TOLERANCE = 0.18
YAW_TOLERANCE = math.radians(8)


def plan_route(x, y, destination, destinations=None, aisle=None):
    """Project the observed pose onto a known lane and return ordered stops.

    `destinations`/`aisle` default to the active layout; pass another layout's
    values (destinations_from_layout(layout), layout['lanes']['aisle']) to plan
    in a different store.
    """
    if destinations is None:
        destinations = DESTINATIONS
        if aisle is None:
            aisle = AISLE
    elif aisle is None:
        aisle = {"y": 0.0, "x_min": 0.0, "x_max": max(d["x"] for d in destinations.values())}
    goal = destinations[destination]
    gx, gy = goal["x"], goal["y"]
    if not all(math.isfinite(value) for value in (x, y)):
        raise ValueError("invalid_pose")

    ay = aisle["y"]
    projections = [(min(max(x, aisle["x_min"]), aisle["x_max"]), ay)]
    for d in destinations.values():
        low, high = sorted((ay, d["y"]))
        projections.append((d["x"], min(max(y, low), high)))
    start = (x, y)
    entry = min(projections, key=lambda point: math.dist(start, point))
    if math.dist(start, entry) > REJOIN_TOLERANCE:
        raise ValueError("outside_guidance_lanes")

    route = [entry]
    if entry[0] != gx:
        route.extend([(entry[0], ay), (gx, ay)])
    route.append((gx, gy))
    # The final stop is always present, including a request at the goal.
    stops = []
    for point in route[:-1]:
        previous = stops[-1] if stops else start
        if math.dist(point, previous) > POSITION_TOLERANCE:
            stops.append(point)
    if not stops or stops[-1] != route[-1]:
        stops.append(route[-1])
    return stops
