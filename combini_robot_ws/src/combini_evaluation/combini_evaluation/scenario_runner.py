#!/usr/bin/env python3
"""Execute a scenario's guidance tasks against bridge_node and score them.

Flow (sim time, 10 Hz):
  1. wait until bridge_node's HTTP /status answers and the ground-truth robot
     pose is streaming;
  2. for each task: POST {action: navigate, destination, request_id}; publish
     /scenario/start_time when the first task is accepted (starts the
     pedestrians); sample ground truth until the bridge reports a terminal
     state (arrived | blocked | timeout | cancelled) or the task timeout
     elapses (then POST stop, outcome 'runner_timeout'); a request the bridge
     refuses for 20 sim-seconds is recorded as outcome 'rejected:<error>';
  3. write results/<scenario>/<run_id>/{run.json, tasks.csv, trajectory.csv}
     (metrics: combini_evaluation.metrics) and exit 0.
Exit code 2 = harness error (results still written when possible).

Ground truth: robot pose from /world/<world>/dynamic_pose/info (Gazebo),
pedestrians from /pedestrians/ground_truth, collision boxes from the
scenario's generated *_semantic.json.
"""
import csv
import json
import math
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64, String

from combini_brain.bridge_config import bridge_port
from combini_brain.store_layout import load_layout, odom_to_world, world_to_odom
from combini_brain.store_routes import destinations_from_layout, plan_route
from combini_evaluation import geometry, metrics
from combini_evaluation.scenario import PEDESTRIAN_RADIUS, load_scenario, scenario_world

TERMINAL = {"arrived", "blocked", "timeout", "cancelled"}
REJECT_RETRY_S = 20.0
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
TASK_FIELDS = [
    "run_id", "scenario", "layout", "seed", "sensor_config", "controller", "task_index",
    "destination", "outcome", "success", "time_to_goal_s", "path_length_m", "reference_length_m",
    "path_efficiency", "spl", "final_pos_error_m", "final_yaw_error_deg", "min_ped_clearance_m",
    "min_fixture_clearance_m", "ped_collisions", "fixture_collisions", "ped_near_misses",
    "personal_space_s", "n_stops", "wait_time_s", "mean_speed", "max_speed",
    "cmd_v_variation", "cmd_w_variation", "odom_drift_m", "n_replans", "n_chimes", "n_samples",
    "detail",
]
TRAJ_FIELDS = ["t", "task_index", "x", "y", "yaw", "odom_x", "odom_y", "odom_yaw", "v_cmd", "w_cmd",
               "nav_state", "nav_detail", "ped_clearance", "fixture_clearance", "nearest_ped"]


def git_revision():
    root = Path(__file__).resolve().parents[2]
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return {"commit": rev or None, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


class Http:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def get(self, path, timeout=1.0):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as reply:
            return json.load(reply)

    def post(self, body, timeout=3.0):
        request = urllib.request.Request(self.base + "/command", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as error:   # 4xx carry a JSON body
            try:
                return json.loads(error.read() or b"{}")
            except json.JSONDecodeError:
                return {"ok": False, "error": f"http_{error.code}"}


class ScenarioRunner(Node):
    def __init__(self):
        super().__init__("scenario_runner")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.scenario = load_scenario(p("scenario", ""))
        seed = int(p("seed", -1))
        self.seed = self.scenario["seed"] if seed < 0 else seed
        self.controller = p("controller", "bridge")
        self.run_id = p("run_id", "") or time.strftime("%Y%m%d-%H%M%S") + f"-seed{self.seed}"
        results = p("results_dir", "") or os.environ.get("COMBINI_RESULTS_DIR") or "results"
        self.run_dir = Path(results).expanduser().resolve() / self.scenario["name"] / self.run_id
        world = p("world_name", "combini_store")
        self.ready_timeout = float(p("ready_timeout_s", 120.0))
        self.http = Http(bridge_port(int(p("bridge_port", 0)) or None))

        self.layout = load_layout(self.scenario["layout"])
        self.spawn = self.layout["spawn"]
        self.destinations = destinations_from_layout(self.layout)
        self.aisle = {k: float(self.layout["lanes"]["aisle"][k]) for k in ("y", "x_min", "x_max")}
        _, semantic = scenario_world(self.scenario["name"])
        boxes = json.loads(Path(semantic).read_text())["collision_boxes"]
        self.box_polys = [geometry.box_polygon(b) for b in boxes]

        self._lock = threading.Lock()
        self.robot = None          # (x, y, yaw) world
        self.odom = None           # (x, y, yaw) odom
        self.peds = []             # [(x, y, name)]
        self.ped_updates = (0, 0, 0)  # pedestrian_sim (ticks, set_pose sent, failed)
        self.cmd = (0.0, 0.0)
        self.nav = {}
        self.gz = GazeboNode()
        self.gz.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._on_pose)
        self.create_subscription(String, "/pedestrians/ground_truth", self._on_peds, 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.chimes = []      # sim times of the robot's attention chimes
        self.create_subscription(String, "/robot/chime",
                                 lambda _msg: self.chimes.append(self.now()), 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.start_pub = self.create_publisher(Float64, "/scenario/start_time", LATCHED)

        self.phase = "wait_ready"
        self.wall_start = time.monotonic()
        self.sim_start = None
        self.task_index = -1
        self.task = None
        self.samples = []          # all trajectory rows
        self.task_results = []
        self.done = False
        self.exit_code = 0
        threading.Thread(target=self._poll_status, daemon=True).start()
        self.create_timer(0.1, self._tick)
        self.get_logger().info(
            f"scenario {self.scenario['name']} seed={self.seed} -> {self.run_dir} (bridge {self.http.base})")

    # ---------------------------------------------------------------- inputs
    def _on_pose(self, msg):
        for pose in msg.pose:
            if pose.name == "combini_robot":
                q = pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                with self._lock:
                    self.robot = (pose.position.x, pose.position.y, yaw)
                return

    def _on_peds(self, msg):
        data = json.loads(msg.data)
        with self._lock:
            self.peds = [(p["x"], p["y"], p["name"]) for p in data["pedestrians"]]
            self.ped_updates = (data.get("ticks", 0), data.get("set_pose_sent", 0),
                                data.get("set_pose_failures", 0))

    def _on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)

    def _on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def _poll_status(self):
        while rclpy.ok() and not self.done:
            try:
                status = self.http.get("/status", timeout=0.5)
                with self._lock:
                    self.nav = status.get("navigation", {}) or {}
                    self.nav["_ok"] = True
            except Exception:
                with self._lock:
                    self.nav = {"_ok": False}
            time.sleep(0.2)

    # ---------------------------------------------------------------- loop
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self):
        if self.done:
            return
        t = self.now()
        with self._lock:
            robot, peds, nav = self.robot, list(self.peds), dict(self.nav)
        try:
            if self.phase == "wait_ready":
                if robot is not None and nav.get("_ok") and t > 0:
                    self.sim_start = t
                    self.get_logger().info(f"bridge and ground truth ready at sim t={t:.1f}")
                    self._next_task(t)
                elif time.monotonic() - self.wall_start > self.ready_timeout:
                    self.get_logger().error("bridge/ground truth not ready: harness error")
                    self.exit_code = 2
                    self._finish(t)
                return
            if robot is not None:
                self._sample(t, robot, peds, nav)
            if self.phase == "submit":
                self._submit(t)
            elif self.phase == "running":
                self._watch(t, nav)
            if self.phase != "finished" and t - self.sim_start > float(self.scenario["time_limit_s"]):
                self.get_logger().warning("scenario time limit reached")
                if self.phase == "running":
                    self._end_task(t, "runner_timeout", "scenario_time_limit", stop=True)
                self._finish(t)
        except Exception as error:   # never hang the benchmark on a harness bug
            self.get_logger().error(f"harness error: {error!r}")
            self.exit_code = 2
            self._finish(t)

    def _sample(self, t, robot, peds, nav):
        x, y, yaw = robot
        poly = geometry.robot_polygon(x, y, yaw)
        ped_clear = geometry.pedestrian_clearance(poly, peds, PEDESTRIAN_RADIUS) if peds else math.inf
        nearest = min(peds, key=lambda p: math.dist(p[:2], (x, y)))[2] if peds else ""
        odom = self.odom or (math.nan, math.nan, math.nan)
        own = self.task is not None and nav.get("request_id") == self.task["request_id"]
        self.samples.append({
            "t": round(t, 3), "task_index": self.task_index if self.phase == "running" else -1,
            "x": x, "y": y, "yaw": yaw, "odom_x": odom[0], "odom_y": odom[1], "odom_yaw": odom[2],
            "v_cmd": self.cmd[0], "w_cmd": self.cmd[1],
            "nav_state": nav.get("state") if own else None,
            "nav_detail": nav.get("detail") if own else None,
            "nav_replans": nav.get("replans") if own else None,
            "ped_clearance": ped_clear,
            "fixture_clearance": geometry.fixture_clearance(poly, self.box_polys),
            "nearest_ped": nearest,
        })

    def _next_task(self, t):
        self.task_index += 1
        if self.task_index >= len(self.scenario["tasks"]):
            self._finish(t)
            return
        spec = self.scenario["tasks"][self.task_index]
        self.task = {"spec": spec, "request_id": f"{self.run_id}-{self.task_index}",
                     "first_try": t, "error": None}
        self.phase = "submit"

    def _submit(self, t):
        spec = self.task["spec"]
        reply = self.http.post({"action": "navigate", "destination": spec["destination"],
                                "request_id": self.task["request_id"],
                                "arrival_say": spec.get("arrival_say", "")})
        if reply.get("ok"):
            with self._lock:
                x, y, yaw = self.robot
            ox, oy, _ = world_to_odom(x, y, yaw, self.spawn)
            try:
                stops = plan_route(ox, oy, spec["destination"], self.destinations, self.aisle)
                ref = metrics.polyline_length([(ox, oy), *stops])
            except ValueError:
                ref = None
            goal = self.destinations[spec["destination"]]
            self.task.update(t_start=t, sample_start=len(self.samples), reference=ref,
                             goal=odom_to_world(goal["x"], goal["y"], goal["yaw"], self.spawn))
            if self.task_index == 0:
                self.start_pub.publish(Float64(data=t))
            self.phase = "running"
            self.get_logger().info(f"task {self.task_index}: {spec['destination']} accepted "
                                   f"(reference {ref if ref is None else round(ref, 2)} m)")
            return
        self.task["error"] = reply.get("error", "unknown")
        if reply.get("error") == "navigation_busy" or t - self.task["first_try"] < REJECT_RETRY_S:
            return  # retry next tick (e.g. sensors still starting)
        self.get_logger().warning(f"task {self.task_index} rejected: {self.task['error']}")
        self._record(t, f"rejected:{self.task['error']}", self.task["error"], [])
        self._next_task(t)

    def _watch(self, t, nav):
        if nav.get("request_id") == self.task["request_id"] and nav.get("state") in TERMINAL:
            self._end_task(t, nav["state"], nav.get("detail"))
        elif t - self.task["t_start"] > float(self.task["spec"]["timeout_s"]):
            self._end_task(t, "runner_timeout", "task_timeout", stop=True)

    def _end_task(self, t, outcome, detail, stop=False):
        if stop:
            self.http.post({"action": "stop", "request_id": self.task["request_id"]})
        rows = [s for s in self.samples[self.task["sample_start"]:]]
        self._record(t, outcome, detail, rows)
        self._next_task(t)

    def _record(self, t, outcome, detail, rows):
        spec = self.task["spec"]
        samples = [{"t": r["t"], "x": r["x"], "y": r["y"], "yaw": r["yaw"], "v_cmd": r["v_cmd"],
                    "w_cmd": r["w_cmd"], "detail": r["nav_detail"],
                    "ped_clearance": r["ped_clearance"], "fixture_clearance": r["fixture_clearance"]}
                   for r in rows]
        goal = self.task.get("goal") or (math.nan, math.nan, math.nan)
        result = metrics.task_metrics(samples, goal, outcome, self.task.get("reference"))
        drift = None
        if rows and math.isfinite(rows[-1]["odom_x"]):
            gx, gy, _ = world_to_odom(rows[-1]["x"], rows[-1]["y"], rows[-1]["yaw"], self.spawn)
            drift = math.dist((gx, gy), (rows[-1]["odom_x"], rows[-1]["odom_y"]))
        replans = [r.get("nav_replans") for r in rows if r.get("nav_replans") is not None]
        t0 = self.task.get("t_start", t)
        chimes = sum(1 for c in self.chimes if t0 <= c <= t)
        result.update(task_index=self.task_index, destination=spec["destination"],
                      detail=detail, odom_drift_m=drift,
                      n_replans=max(replans) if replans else 0, n_chimes=chimes)
        self.task_results.append(result)
        self.get_logger().info(
            f"task {self.task_index} {spec['destination']}: {outcome} success={result['success']} "
            f"t={result.get('time_to_goal_s', 0):.1f}s pos_err={result.get('final_pos_error_m', float('nan')):.3f}")

    # ---------------------------------------------------------------- output
    def _finish(self, t):
        if self.done:
            return
        self.done = True
        self.phase = "finished"
        try:
            self._write(t)
        except Exception as error:
            self.get_logger().error(f"could not write results: {error!r}")
            self.exit_code = 2
        raise SystemExit(self.exit_code)

    def _write(self, t):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        wall = time.monotonic() - self.wall_start
        sim = (t - self.sim_start) if self.sim_start is not None else 0.0
        common = {"run_id": self.run_id, "scenario": self.scenario["name"],
                  "layout": self.scenario["layout"], "seed": self.seed,
                  "sensor_config": self.scenario["sensor_config"], "controller": self.controller}
        run = {**common, **git_revision(),
               "description": self.scenario["description"], "hypothesis": self.scenario["hypothesis"],
               "sim_start_s": self.sim_start, "sim_end_s": t, "sim_duration_s": sim,
               "wall_duration_s": wall, "real_time_factor": (sim / wall) if wall > 0 else None,
               "harness_exit_code": self.exit_code,
               "pedestrian_ticks": self.ped_updates[0],
               "pedestrian_set_pose_sent": self.ped_updates[1],
               "pedestrian_set_pose_failures": self.ped_updates[2],
               "n_tasks": len(self.scenario["tasks"]), "tasks": self.task_results,
               "success_rate": (sum(r["success"] for r in self.task_results) / len(self.scenario["tasks"])),
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (self.run_dir / "run.json").write_text(json.dumps(run, indent=1, default=float) + "\n")
        with open(self.run_dir / "tasks.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, TASK_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for r in self.task_results:
                writer.writerow({**common, **{k: _csv(v) for k, v in r.items()}})
        with open(self.run_dir / "trajectory.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, TRAJ_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in self.samples:
                writer.writerow({k: _csv(v) for k, v in row.items()})
        self.get_logger().info(f"results written to {self.run_dir} (sim {sim:.0f}s, wall {wall:.0f}s)")


def _csv(value):
    if isinstance(value, float):
        return "" if math.isnan(value) else ("inf" if math.isinf(value) else round(value, 4))
    return "" if value is None else value


def main():
    rclpy.init()
    node = ScenarioRunner()
    code = 0
    try:
        rclpy.spin(node)
    except SystemExit as stop:
        code = int(stop.code or 0)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        code = 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
