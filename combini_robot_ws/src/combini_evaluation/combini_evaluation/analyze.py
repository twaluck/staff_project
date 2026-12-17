#!/usr/bin/env python3
"""Aggregate benchmark results into tables (and figures).

  ros2 run combini_evaluation analyze_results [--results results] [--no-figures]

Reads every <results>/<scenario>/<run_id>/tasks.csv and writes
  summary.csv / summary.md   one row per (scenario, layout, sensor_config,
                             controller): N tasks, success rate with 95%
                             Wilson CI, mean +/- std of the main metrics
  figures/<scenario>.png     ground-truth trajectories of all runs over the
                             layout's ground-truth occupancy map
  figures/time_to_goal.png   box plot per scenario
Missing values (e.g. no pedestrians -> no pedestrian clearance) are skipped.

Run validity: a run with customers is excluded (and listed) when more than
MAX_SET_POSE_FAILURE_RATE of its set_pose_vector requests failed or its
customer update rate fell below MIN_PEDESTRIAN_HZ (nominal 20 Hz), because
the customers then jump instead of walking. --include-invalid keeps them.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from combini_evaluation.metrics import wilson_interval

GROUP = ("scenario", "layout", "sensor_config", "controller")
METRICS = [("time_to_goal_s", "time [s]"), ("path_efficiency", "path eff."), ("spl", "SPL"),
           ("final_pos_error_m", "pos err [m]"), ("final_yaw_error_deg", "yaw err [deg]"),
           ("min_ped_clearance_m", "min ped clr [m]"), ("min_fixture_clearance_m", "min fix clr [m]"),
           ("n_stops", "stops"), ("wait_time_s", "wait [s]"), ("n_replans", "replans"),
           ("n_chimes", "chimes"),
           ("odom_drift_m", "odom drift [m]")]
COUNTS = [("ped_collisions", "ped coll."), ("fixture_collisions", "fix coll."),
          ("ped_near_misses", "near miss")]
MAX_SET_POSE_FAILURE_RATE = 0.05
MIN_PEDESTRIAN_HZ = 15.0


def number(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def run_validity(run):
    """(ok, reason) for one run.json dict; runs without customers are always ok."""
    ticks = number(run.get("pedestrian_ticks")) or 0
    if ticks <= 0:
        return True, ""
    sent = number(run.get("pedestrian_set_pose_sent")) or 0
    failures = number(run.get("pedestrian_set_pose_failures")) or 0
    duration = number(run.get("sim_duration_s")) or 0
    rate = failures / sent if sent else 1.0
    hz = ticks / duration if duration else 0.0
    if rate > MAX_SET_POSE_FAILURE_RATE:
        return False, f"set_pose failure rate {rate:.0%}"
    if hz < MIN_PEDESTRIAN_HZ:
        return False, f"customer update rate {hz:.1f} Hz"
    return True, ""


def load(results, include_invalid=False):
    """Task rows of every run (each row gets the run's real_time_factor) and
    the list of (run dir, reason) excluded as invalid."""
    rows, invalid = [], []
    for path in sorted(results.glob("*/*/tasks.csv")):
        run_json = path.with_name("run.json")
        run = json.loads(run_json.read_text()) if run_json.is_file() else {}
        ok, reason = run_validity(run)
        if not ok:
            invalid.append((path.parent.relative_to(results), reason))
            if not include_invalid:
                continue
        with open(path, newline="") as stream:
            for row in csv.DictReader(stream):
                row["real_time_factor"] = run.get("real_time_factor")
                rows.append(row)
    return rows, invalid


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None, 0
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0), len(vals)


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in GROUP)].append(row)
    table = []
    for key, items in sorted(groups.items()):
        n = len(items)
        k = sum(r["success"] == "True" for r in items)
        lo, hi = wilson_interval(k, n)
        entry = dict(zip(GROUP, key), n_tasks=n, n_runs=len({r["run_id"] for r in items}),
                     successes=k, success_rate=k / n if n else None, success_ci_low=lo, success_ci_high=hi,
                     outcomes=";".join(f"{o}:{c}" for o, c in sorted(
                         _count(r["outcome"] for r in items).items())))
        for name, _ in METRICS:
            m, s, _ = mean_std(number(r.get(name)) for r in items)
            entry[f"{name}_mean"], entry[f"{name}_std"] = m, s
        entry["rtf_mean"] = mean_std(number(r.get("real_time_factor")) for r in items)[0]
        for name, _ in COUNTS:
            entry[f"{name}_total"] = sum(int(number(r.get(name)) or 0) for r in items)
        table.append(entry)
    return table


def _count(values):
    out = defaultdict(int)
    for v in values:
        out[v] += 1
    return out


def fmt(m, s=None, digits=2):
    if m is None:
        return "-"
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s else "")


def markdown(table):
    head = ["scenario", "layout", "sensors", "ctrl", "N", "success [95% CI]"]
    head += [label for _, label in METRICS] + [label for _, label in COUNTS] + ["RTF", "outcomes"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in table:
        cells = [e["scenario"], e["layout"], e["sensor_config"], e["controller"], str(e["n_tasks"]),
                 f"{e['success_rate']:.2f} [{e['success_ci_low']:.2f}, {e['success_ci_high']:.2f}]"]
        cells += [fmt(e[f"{n}_mean"], e[f"{n}_std"]) for n, _ in METRICS]
        cells += [str(e[f"{n}_total"]) for n, _ in COUNTS] + [fmt(e["rtf_mean"]), e["outcomes"]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def figures(results, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: skipping figures")
        return
    from combini_evaluation.scenario import scenario_world
    out = results / "figures"
    out.mkdir(exist_ok=True)
    by_scenario = defaultdict(set)
    for r in rows:
        by_scenario[r["scenario"]].add(r["run_id"])
    for name, run_ids in sorted(by_scenario.items()):
        try:
            _, semantic = scenario_world(name)
            boxes = json.loads(Path(semantic).read_text())["collision_boxes"]
        except FileNotFoundError:
            boxes = []
        fig, ax = plt.subplots(figsize=(6, 6))
        for b in boxes:
            (cx, cy), (sx, sy) = b["center"][:2], b["size"][:2]
            if abs(b.get("yaw", 0.0)) > 1e-6:
                continue
            ax.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.55", lw=0))
        for run_id in sorted(run_ids):
            traj = results / name / run_id / "trajectory.csv"
            if not traj.is_file():
                continue
            with open(traj, newline="") as stream:
                pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(stream)]
            if pts:
                ax.plot(*zip(*pts), lw=1.2, label=run_id)
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.set_xlabel("world x [m]")
        ax.set_ylabel("world y [m]")
        if len(run_ids) <= 8:
            ax.legend(fontsize=6, loc="best")
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
    names = sorted(by_scenario)
    data = [[number(r["time_to_goal_s"]) for r in rows if r["scenario"] == n
             and number(r["time_to_goal_s"]) is not None] for n in names]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.8), 4))
    ax.boxplot(data, labels=[n.split("_")[0] for n in names])
    ax.set_ylabel("time to goal [s] (all outcomes)")
    fig.tight_layout()
    fig.savefig(out / "time_to_goal.png", dpi=150)
    plt.close(fig)
    print(f"figures -> {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--include-invalid", action="store_true",
                        help="keep runs whose customer simulation degraded (see module doc)")
    args = parser.parse_args(argv)
    results = Path(args.results).expanduser().resolve()
    rows, invalid = load(results, args.include_invalid)
    for run_dir, reason in invalid:
        print(f"WARNING: {'kept' if args.include_invalid else 'excluded'} invalid run {run_dir}: {reason}")
    if not rows:
        print(f"no tasks.csv found under {results}")
        return 1
    table = summarise(rows)
    with open(results / "summary.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    md = markdown(table)
    (results / "summary.md").write_text(
        f"# Benchmark summary\n\n{len(rows)} tasks from "
        f"{len({r['run_id'] + r['scenario'] for r in rows})} runs"
        + (f"; {len(invalid)} invalid run(s) {'kept' if args.include_invalid else 'excluded'}: "
           + ", ".join(f"{d} ({why})" for d, why in invalid) if invalid else "")
        + ".\n\n" + md)
    print(md)
    if not args.no_figures:
        figures(results, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
