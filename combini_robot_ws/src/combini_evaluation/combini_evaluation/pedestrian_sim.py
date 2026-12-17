#!/usr/bin/env python3
"""Move the scenario's customer models in Gazebo, in simulation time.

The person models ped_<name> are static models in the pre-generated scenario
world; this node teleports all of them each tick with one
/world/<world>/set_pose_vector request (verified: gpu_lidar, cameras and the
range sensors see the new poses). Motion comes from
combini_evaluation.pedestrians (deterministic for a given seed).

Clock: pedestrian time t starts when the scenario runner publishes the first
task's acceptance time on /scenario/start_time (std_msgs/Float64, latched);
until then everyone holds the initial pose. This makes runs reproducible
regardless of how long Gazebo and the nodes take to start. With
autostart:=true (interactive use, no runner) the clock starts at the first
tick instead.

Why a child process sends the poses: gz.transport13's Python Node.request()
holds the GIL for the whole blocking call. Any gz subscription callback that
arrives meanwhile (here /dynamic_pose/info) then stalls gz-transport's
receive thread waiting for the GIL, the service reply cannot be delivered and
the request times out, freezing this node's timer too. Measured in s05: 155 of
216 requests failed and the pose rate fell from 20 Hz to ~1.7 Hz. The child
process has no subscriptions, so it cannot deadlock.

Publishes /pedestrians/ground_truth (std_msgs/String, JSON) at the tick rate:
  {"stamp": <sim s>, "t": <pedestrian s>, "radius": 0.25, "ticks", "set_pose_failures",
   "pedestrians": [{"name", "x", "y", "yaw", "vx", "vy", "state"}, ...]}
(world frame).
"""
import json
import math
import multiprocessing
import threading

import rclpy
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64, String

from combini_evaluation.pedestrians import Pedestrian
from combini_evaluation.scenario import PEDESTRIAN_RADIUS, load_scenario

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class PedestrianSim(Node):
    def __init__(self):
        super().__init__("pedestrian_sim")
        scenario = self.declare_parameter("scenario", "").value
        seed = int(self.declare_parameter("seed", -1).value)
        world = self.declare_parameter("world_name", "combini_store").value
        rate = float(self.declare_parameter("rate", 20.0).value)
        self.autostart = bool(self.declare_parameter("autostart", False).value)
        if not scenario:
            raise SystemExit("set -p scenario:=<name or yaml>")
        self.scenario = load_scenario(scenario)
        self.seed = self.scenario["seed"] if seed < 0 else seed
        self.peds = [Pedestrian(spec, self.seed) for spec in self.scenario["pedestrians"]]
        self.service = f"/world/{world}/set_pose_vector"
        self.gz = GazeboNode()
        self._robot = None
        self._lock = threading.Lock()
        self.gz.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._on_pose)
        self.start_time = None
        self.create_subscription(Float64, "/scenario/start_time", self._on_start, LATCHED)
        self.create_subscription(String, "/robot/chime", self._on_chime, 10)
        self.pub = self.create_publisher(String, "/pedestrians/ground_truth", 10)
        self.last_t = None
        self.failures = 0   # set_pose_vector requests that failed or timed out (pose held one tick)
        self.ticks = 0
        self.sent = 0       # requests actually sent (ticks coalesced while one is in flight)
        self._warn_at = 1
        ctx = multiprocessing.get_context("spawn")
        self._sent = ctx.Value("i", 0)
        self._failures = ctx.Value("i", 0)
        self._conn, child_conn = ctx.Pipe(duplex=False)[::-1]
        self._worker = ctx.Process(target=_set_pose_worker, daemon=True, name="set_pose_sender",
                                   args=(child_conn, self.service, self._sent, self._failures))
        self._worker.start()
        child_conn.close()
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f"{len(self.peds)} pedestrians for scenario '{self.scenario['name']}' (seed {self.seed}); "
            "waiting for /scenario/start_time")

    def _on_pose(self, msg):
        for pose in msg.pose:
            if pose.name == "combini_robot":
                with self._lock:
                    self._robot = (pose.position.x, pose.position.y)
                return

    def _on_chime(self, msg):
        if self.start_time is None:
            return
        t = max(0.0, self.get_clock().now().nanoseconds * 1e-9 - self.start_time)
        with self._lock:
            robot = self._robot
        heard = [p.name for p in self.peds if p.hear_chime(t, robot)]
        self.get_logger().info(f"robot chimed ({msg.data}); heard by {', '.join(heard) or 'nobody'}")

    def _on_start(self, msg):
        if self.start_time is None:
            self.start_time = msg.data
            self.get_logger().info(f"pedestrian clock started at sim t={msg.data:.2f}")

    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0 or not self.peds:
            return
        if self.start_time is None and self.autostart:
            self.start_time = now
            self.get_logger().info(f"pedestrian clock autostarted at sim t={now:.2f}")
        t = 0.0 if self.start_time is None else max(0.0, now - self.start_time)
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.ticks += 1
        with self._lock:
            robot = self._robot
        running = self.start_time is not None
        states = [p.step(t, dt if running else 0.0, robot if running else None) for p in self.peds]
        request = Pose_V()
        for ped, st in zip(self.peds, states):
            pose = request.pose.add()
            pose.name = f"ped_{ped.name}"
            pose.position.x, pose.position.y, pose.position.z = st.x, st.y, 0.0
            pose.orientation.z, pose.orientation.w = math.sin(st.yaw / 2), math.cos(st.yaw / 2)
        try:                                # newest poses win in the worker
            self._conn.send_bytes(request.SerializeToString())
        except (BrokenPipeError, OSError):
            pass
        self.sent, self.failures = self._sent.value, self._failures.value
        if self.failures >= self._warn_at:  # log at 1, 10, 100, 200, ... failures
            self._warn_at = 10 if self._warn_at == 1 else (self._warn_at * 10 if self._warn_at < 100 else self._warn_at + 100)
            self.get_logger().warning(f"{self.service} failed ({self.failures}x of {self.sent})")
        self.pub.publish(String(data=json.dumps({
            "stamp": round(now, 4), "t": round(t, 4), "running": running,
            "radius": PEDESTRIAN_RADIUS, "ticks": self.ticks, "set_pose_sent": self.sent, "set_pose_failures": self.failures,
            "pedestrians": [{"name": p.name, "x": round(s.x, 4), "y": round(s.y, 4),
                             "yaw": round(s.yaw, 4), "vx": round(s.vx, 4), "vy": round(s.vy, 4),
                             "state": s.state} for p, s in zip(self.peds, states)],
        })))


def _set_pose_worker(conn, service, sent, failures):
    """Child process: send the newest Pose_V to set_pose_vector, drop stale ones."""
    node = GazeboNode()
    while True:
        try:
            data = conn.recv_bytes()
            while conn.poll(0):             # coalesce: keep only the newest poses
                data = conn.recv_bytes()
        except (EOFError, OSError, KeyboardInterrupt):
            return
        request = Pose_V()
        request.ParseFromString(data)
        ok, reply = node.request(service, request, Pose_V, Boolean, 1000)
        with sent.get_lock():
            sent.value += 1
        if not (ok and reply.data):
            with failures.get_lock():
                failures.value += 1


def main():
    rclpy.init()
    node = PedestrianSim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node._conn.close()
        node._worker.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
