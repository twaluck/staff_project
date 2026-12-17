import csv

from combini_evaluation import analyze
from combini_evaluation.benchmark import parse_seeds


def test_parse_seeds():
    assert parse_seeds("0-2,5") == [0, 1, 2, 5]


def test_summary_from_synthetic_results(tmp_path):
    fields = ["run_id", "scenario", "layout", "sensor_config", "controller", "outcome", "success",
              "time_to_goal_s", "spl", "min_ped_clearance_m", "ped_collisions"]
    for run, ok, time in (("r1", "True", "10"), ("r2", "False", "20")):
        d = tmp_path / "sA" / run
        d.mkdir(parents=True)
        with open(d / "tasks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerow({"run_id": run, "scenario": "sA", "layout": "L", "sensor_config": "lidar",
                        "controller": "bridge", "outcome": "arrived" if ok == "True" else "blocked",
                        "success": ok, "time_to_goal_s": time, "spl": "1" if ok == "True" else "0",
                        "min_ped_clearance_m": "", "ped_collisions": "1"})
    assert analyze.main(["--results", str(tmp_path), "--no-figures"]) == 0
    rows = list(csv.DictReader(open(tmp_path / "summary.csv")))
    assert len(rows) == 1
    row = rows[0]
    assert row["n_tasks"] == "2" and float(row["success_rate"]) == 0.5
    assert float(row["time_to_goal_s_mean"]) == 15.0
    assert row["min_ped_clearance_m_mean"] == "" and row["ped_collisions_total"] == "2"
    assert "arrived:1;blocked:1" in row["outcomes"]


def test_run_validity():
    assert analyze.run_validity({}) == (True, "")                       # no run.json
    assert analyze.run_validity({"pedestrian_ticks": 0})[0]             # no customers
    good = {"pedestrian_ticks": 2589, "pedestrian_set_pose_sent": 2588,
            "pedestrian_set_pose_failures": 0, "sim_duration_s": 128.0}
    assert analyze.run_validity(good)[0]
    # the v1 GIL bug: s05 had 531 ticks in 127 s and 134/529 failures
    bad = {"pedestrian_ticks": 531, "pedestrian_set_pose_sent": 529,
           "pedestrian_set_pose_failures": 134, "sim_duration_s": 127.4}
    ok, reason = analyze.run_validity(bad)
    assert not ok and "failure rate" in reason
    slow = dict(good, pedestrian_ticks=600)
    assert not analyze.run_validity(slow)[0]


def test_invalid_runs_excluded(tmp_path):
    import json
    fields = ["run_id", "scenario", "layout", "sensor_config", "controller", "outcome", "success"]
    for run, failures in (("good", 0), ("bad", 300)):
        d = tmp_path / "sA" / run
        d.mkdir(parents=True)
        with open(d / "tasks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerow({"run_id": run, "scenario": "sA", "layout": "L", "sensor_config": "lidar",
                        "controller": "bridge", "outcome": "arrived", "success": "True"})
        (d / "run.json").write_text(json.dumps({
            "pedestrian_ticks": 2000, "pedestrian_set_pose_sent": 2000,
            "pedestrian_set_pose_failures": failures, "sim_duration_s": 100.0,
            "real_time_factor": 0.8}))
    rows, invalid = analyze.load(tmp_path)
    assert [r["run_id"] for r in rows] == ["good"] and len(invalid) == 1
    rows, _ = analyze.load(tmp_path, include_invalid=True)
    assert len(rows) == 2
    assert analyze.main(["--results", str(tmp_path), "--no-figures"]) == 0
    row = next(csv.DictReader(open(tmp_path / "summary.csv")))
    assert row["n_tasks"] == "1" and abs(float(row["rtf_mean"]) - 0.8) < 1e-9
