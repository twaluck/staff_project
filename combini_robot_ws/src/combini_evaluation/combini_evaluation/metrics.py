"""Ground-truth task metrics (pure functions; units: m, s, rad unless noted).

A task is scored from the runner's trajectory samples (10 Hz, sim time) taken
between the moment the guidance request is accepted and the moment the
controller reports a terminal state. Every sample carries the ground-truth
robot pose (Gazebo world frame), the commanded velocity, the bridge
navigation state/detail and the clearances computed with
combini_evaluation.geometry.

Definitions (also documented in docs/SIMULATION_ENVIRONMENT.md):
  success              outcome == 'arrived' AND final_pos_error_m <= 0.25
                       AND final_yaw_error_deg <= 15
  time_to_goal_s       t_end - t_start (sim time)
  path_length_m        sum of ground-truth displacements between samples
  reference_length_m   length of the lane-graph route (store_routes.plan_route)
                       from the task start pose, i.e. the shortest legal path
  path_efficiency      reference_length / path_length (1 = no detour)
  spl                  success * reference / max(reference, path_length)
                       (Anderson et al. 2018, Success weighted by Path Length)
  final_pos_error_m    ||final position - goal position|| (ground truth)
  final_yaw_error_deg  |wrap(final yaw - goal yaw)|
  min_ped_clearance_m  min gap between robot footprint and pedestrian discs
  min_fixture_clearance_m  min gap between robot footprint and collision boxes
  ped_collisions / fixture_collisions
                       number of entries into clearance <= 0 (hysteresis 0.05 m)
  ped_near_misses      entries into pedestrian clearance < 0.30 m (hysteresis)
  personal_space_s     time with pedestrian clearance < 0.45 m (Hall's intimate zone)
  n_stops / wait_time_s
                       episodes / total time with bridge detail
                       'waiting_for_clearance' (stop for an obstacle ahead)
  mean_speed / max_speed
                       path_length / duration, max per-sample ground-truth speed
  cmd_v_variation / cmd_w_variation
                       sum |delta commanded v| (resp. w) per second (smoothness)
"""
import math

SUCCESS_POS_TOL = 0.25
SUCCESS_YAW_TOL_DEG = 15.0
NEAR_MISS_M = 0.30
PERSONAL_SPACE_M = 0.45
HYSTERESIS_M = 0.05


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def polyline_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def count_entries(values, threshold, hysteresis=HYSTERESIS_M, inclusive=False):
    """Number of times `values` drops below (or to, if inclusive) `threshold`.
    A new entry is only counted after the value rose above threshold + hysteresis."""
    count, inside = 0, False
    for v in values:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        below = v <= threshold if inclusive else v < threshold
        if not inside and below:
            count += 1
            inside = True
        elif inside and v > threshold + hysteresis:
            inside = False
    return count


def time_where(times, flags):
    """Total time for which flags[i] holds over [times[i], times[i+1])."""
    return sum(t1 - t0 for t0, t1, f in zip(times, times[1:], flags) if f)


def episodes(flags):
    """Number of rising edges in a boolean sequence."""
    count, prev = 0, False
    for f in flags:
        if f and not prev:
            count += 1
        prev = bool(f)
    return count


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _finite_min(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return min(vals) if vals else None


def task_metrics(samples, goal, outcome, reference_length):
    """samples: list of dicts with keys t, x, y, yaw, v_cmd, w_cmd, detail,
    ped_clearance, fixture_clearance (world frame). goal: (x, y, yaw) world."""
    result = {"outcome": outcome, "reference_length_m": reference_length}
    if not samples:
        result.update(success=False, n_samples=0)
        return result
    times = [s["t"] for s in samples]
    points = [(s["x"], s["y"]) for s in samples]
    duration = times[-1] - times[0]
    length = polyline_length(points)
    last = samples[-1]
    pos_err = math.dist((last["x"], last["y"]), goal[:2])
    yaw_err = abs(math.degrees(wrap(last["yaw"] - goal[2])))
    success = outcome == "arrived" and pos_err <= SUCCESS_POS_TOL and yaw_err <= SUCCESS_YAW_TOL_DEG
    ped = [s.get("ped_clearance") for s in samples]
    fix = [s.get("fixture_clearance") for s in samples]
    waiting = [s.get("detail") == "waiting_for_clearance" for s in samples]
    speeds = [math.dist(a, b) / (t1 - t0)
              for a, b, t0, t1 in zip(points, points[1:], times, times[1:]) if t1 > t0]
    v_cmd = [s.get("v_cmd", 0.0) for s in samples]
    w_cmd = [s.get("w_cmd", 0.0) for s in samples]
    per_s = 1.0 / duration if duration > 0 else 0.0
    ref = reference_length
    result.update(
        success=bool(success),
        n_samples=len(samples),
        time_to_goal_s=duration,
        path_length_m=length,
        path_efficiency=(ref / length) if (ref is not None and length > 1e-6) else None,
        spl=(float(success) * ref / max(ref, length)) if ref else None,
        final_pos_error_m=pos_err,
        final_yaw_error_deg=yaw_err,
        min_ped_clearance_m=_finite_min(ped),
        min_fixture_clearance_m=_finite_min(fix),
        ped_collisions=count_entries([v if v is not None and math.isfinite(v) else None for v in ped],
                                     0.0, inclusive=True),
        fixture_collisions=count_entries([v if v is not None and math.isfinite(v) else None for v in fix],
                                         0.0, inclusive=True),
        ped_near_misses=count_entries([v if v is not None and math.isfinite(v) else None for v in ped],
                                      NEAR_MISS_M),
        personal_space_s=time_where(times, [v is not None and v < PERSONAL_SPACE_M for v in ped]),
        n_stops=episodes(waiting),
        wait_time_s=time_where(times, waiting),
        mean_speed=length / duration if duration > 0 else 0.0,
        max_speed=max(speeds) if speeds else 0.0,
        cmd_v_variation=sum(abs(b - a) for a, b in zip(v_cmd, v_cmd[1:])) * per_s,
        cmd_w_variation=sum(abs(b - a) for a, b in zip(w_cmd, w_cmd[1:])) * per_s,
    )
    return result
