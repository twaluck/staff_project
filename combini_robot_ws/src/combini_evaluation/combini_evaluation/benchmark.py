#!/usr/bin/env python3
"""Batch-run scenarios x seeds headless and index the results.

  ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4
  ros2 run combini_evaluation run_benchmark --scenarios s00_empty_single_goal,s03_crossing_customer --seeds 0,1

Each run is `ros2 launch combini_evaluation scenario.launch.py` in its own
process group with a unique ROS_DOMAIN_ID, GZ_PARTITION and bridge port, so
runs never see each other or a simulator the user is running. A run that
exceeds its wall-clock budget (2 x scenario time limit + 180 s) is killed
(whole process group). A harness failure (non-zero exit or no run.json) is
retried once. Every attempt is appended to <results>/index.csv.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from combini_evaluation.scenario import list_scenarios, load_scenario

INDEX_FIELDS = ["run_id", "scenario", "seed", "attempt", "exit_code", "status", "wall_s",
                "success_rate", "results_dir", "log"]


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            seeds.extend(range(lo, hi + 1))
        elif part.strip():
            seeds.append(int(part))
    return seeds


def stop_group(proc, grace=20):
    """SIGINT the launch's process group, then SIGTERM/SIGKILL stragglers."""
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            # children (gz sim) can outlive the launch process: check the group
            os.killpg(proc.pid, 0)
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return
        time.sleep(1)


def run_one(scenario, seed, attempt, slot, args, results):
    variant = args.controller + ("" if args.chime == "auto" else f"-chime{args.chime}")
    run_id = f"seed{seed:03d}-{variant}-{args.tag}" + (f"-retry{attempt}" if attempt else "")
    domain = 60 + slot % 40
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), GZ_PARTITION=f"combini_bench_{domain}",
               COMBINI_BRIDGE_PORT=str(5200 + domain), PATH="/usr/bin:" + os.environ.get("PATH", ""))
    log_dir = results / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{scenario['name']}__{run_id}.log"
    cmd = ["ros2", "launch", "combini_evaluation", "scenario.launch.py",
           f"scenario:={scenario['name']}", f"seed:={seed}", f"run_id:={run_id}",
           f"results_dir:={results}", f"headless:={'true' if args.headless else 'false'}",
           f"bridge_port:={5200 + domain}", f"controller:={args.controller}", f"chime:={args.chime}"]
    budget = 2 * float(scenario["time_limit_s"]) + 180
    start = time.monotonic()
    with open(log, "w") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            code = proc.wait(budget)
            status = "ok"
        except subprocess.TimeoutExpired:
            code, status = -9, "wall_timeout"
        finally:
            stop_group(proc)
    wall = time.monotonic() - start
    run_json = results / scenario["name"] / run_id / "run.json"
    success = None
    if run_json.is_file():
        data = json.loads(run_json.read_text())
        success = data.get("success_rate")
        if data.get("harness_exit_code"):
            status = "harness_error"
    elif status == "ok":
        status = "no_results"
    return {"run_id": run_id, "scenario": scenario["name"], "seed": seed, "attempt": attempt,
            "exit_code": code, "status": status, "wall_s": round(wall, 1),
            "success_rate": success, "results_dir": str(run_json.parent), "log": str(log)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenarios", default="all", help="'all' or comma-separated names")
    parser.add_argument("--seeds", default="0", help="e.g. 0-4 or 0,3,7")
    parser.add_argument("--results", default="results", help="results directory (default ./results)")
    parser.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"), help="run id suffix")
    parser.add_argument("--gui", dest="headless", action="store_false", help="show the Gazebo GUI")
    parser.add_argument("--controller", default="replan", choices=["replan", "stop"],
                        help="bridge_node navigation_mode (stop = original baseline)")
    parser.add_argument("--chime", default="auto", choices=["auto", "true", "false"],
                        help="attention chime (auto: on with replan, off with stop)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    names = list_scenarios() if args.scenarios == "all" else args.scenarios.split(",")
    scenarios = [load_scenario(n) for n in names]
    seeds = parse_seeds(args.seeds)
    results = Path(args.results).expanduser().resolve()
    plan = [(s, seed) for s in scenarios for seed in seeds]
    est = sum(float(s["time_limit_s"]) for s, _ in plan)
    print(f"{len(plan)} runs ({len(scenarios)} scenarios x {len(seeds)} seeds) -> {results}; "
          f"worst-case sim time {est / 60:.0f} min")
    if args.dry_run:
        for s, seed in plan:
            print(f"  {s['name']} seed={seed}")
        return 0
    results.mkdir(parents=True, exist_ok=True)
    index = results / "index.csv"
    new = not index.is_file()
    failures = 0
    with open(index, "a", newline="") as stream:
        writer = csv.DictWriter(stream, INDEX_FIELDS)
        if new:
            writer.writeheader()
        for slot, (scenario, seed) in enumerate(plan):
            for attempt in (0, 1):
                row = run_one(scenario, seed, attempt, slot * 2 + attempt, args, results)
                writer.writerow(row)
                stream.flush()
                print(f"[{slot + 1}/{len(plan)}] {row['scenario']} seed={seed} -> {row['status']} "
                      f"success_rate={row['success_rate']} ({row['wall_s']} s)", flush=True)
                if row["status"] == "ok":
                    break
            else:
                failures += 1
    print(f"done: {len(plan) - failures}/{len(plan)} runs completed; analyse with "
          f"'ros2 run combini_evaluation analyze_results --results {results}'")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
