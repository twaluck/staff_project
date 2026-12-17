#!/usr/bin/env python3
"""HTTP bridge for named, sensor-checked Gazebo guidance routes.

ROS parameter navigation_mode:
  stop    the original controller: follow the surveyed lanes, stop while the
          forward LiDAR cone (+-25 deg) has a return under 0.65 m, resume after
          1 s clear, give up ('blocked') after 20 s of waiting.
  replan  (default) the same lane following and safety stop, but after
          REPLAN_WAIT_S of waiting the robot plans a new path around what the
          LiDAR sees (combini_brain.grid_planner: occupancy grid of the layout's
          walls and fixtures + current scan returns, A*), either a sidestep
          around the obstacle or another aisle, and follows it. It gives up
          after GIVE_UP_S of cumulative waiting or MAX_REPLANS replans. A
          request from off the lanes is also planned on the grid instead of
          being rejected.
          Look-ahead: while driving, a LiDAR return in the corridor ahead
          (LOOKAHEAD_M, +-CORRIDOR_HALF_M) that is not a known wall or fixture
          (e.g. an oncoming customer) triggers a replan at once, so the robot
          steers round it early instead of stopping at 0.65 m. At most one
          look-ahead replan per LOOKAHEAD_INTERVAL_S; they do not count
          towards MAX_REPLANS.
          Safety stop in replan mode: the 0.65 m cone reacts to returns that
          are not known walls/fixtures (those are kept >= 0.36 m away by the
          planner); anything at all closer than HARD_STOP_M still stops it.
          Replanned paths end on the destination's surveyed approach (the
          last APPROACH_M of its lane), so the robot still arrives alongside
          the fixture and turns to face it, as on the lanes; driving at a shelf
          head-on would trip the 0.65 m safety stop next to the goal.

ROS parameter chime (auto|true|false; auto = on in replan mode, off in stop
mode): publish /robot/chime (std_msgs/String reason) when the robot meets an
unknown obstacle ahead or has to stop for one, at most every CHIME_INTERVAL_S.
combini_control/chime_node plays it ("ti-ni-ni"); simulated customers hear it
(combini_evaluation.pedestrians: hears_chime) and step aside.
"""
import json, math, threading, time, uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from sensor_msgs.msg import LaserScan

from combini_brain.bridge_config import bridge_port
from combini_brain.grid_planner import GridPlanner, scan_to_points
from combini_brain.store_layout import odom_to_world, world_to_odom
from combini_brain.store_routes import (
    AISLE, DESTINATIONS, LAYOUT, POSITION_TOLERANCE, SPAWN, YAW_TOLERANCE, plan_route,
)

NAVIGATION_MODES = ("stop", "replan")
STOP_GIVE_UP_S = 20.0   # 'stop' mode: wait this long, then report blocked
REPLAN_WAIT_S = 3.0     # 'replan' mode: wait this long before planning around
GIVE_UP_S = 20.0        # 'replan' mode: cumulative waiting before blocked
MAX_REPLANS = 8
LOOKAHEAD_M = 3.0         # look-ahead corridor length from the robot centre
CORRIDOR_HALF_M = 0.40    # half-width: robot half-width 0.23 m + 0.17 m margin
LOOKAHEAD_INTERVAL_S = 2.0
SWEEP_KEEP_OUT_M = 0.8    # swept obstacle strips stop this far from the robot
APPROACH_M = 0.8          # replanned paths join the destination's lane this far out
CHIME_INTERVAL_S = 4.0
HARD_STOP_M = 0.30        # replan mode: stop for any return this close, known or not

# ── Pose (entrance-relative, from the simulated model) ─────────────────────────────────────────────────
_pose      = {"x": 0.0, "y": 0.0, "yaw": math.pi / 2}
_pose_lock = threading.Lock()

# ── Navigation ────────────────────────────────────────────────────────────────
_nav_thread: threading.Thread | None = None
_nav_cancel = threading.Event()
_nav_status = {
    "state": "idle", "destination": None, "detail": None,
    "request_id": None, "updated_at": time.time(),
}
_nav_status_lock = threading.Lock()

def _set_nav_status(**values):
    with _nav_status_lock:
        _nav_status.update(values, updated_at=time.time())
        return dict(_nav_status)


def _nav_snapshot():
    with _nav_status_lock:
        return dict(_nav_status)


class BridgeNode(Node):
    # Defaults = the original 'stop' behaviour (also for unit tests that build
    # the node without __init__); __init__ sets them from navigation_mode.
    navigation_mode = "stop"
    block_timeout = STOP_GIVE_UP_S
    _planner = None
    _lookahead_at = -math.inf
    chime_enabled = False
    _chimed_at = -math.inf

    def __init__(self):
        super().__init__("bridge_node")
        self.cmd_pub = self.create_publisher(Twist,  "/cmd_vel",    10)
        self.tts_pub = self.create_publisher(String, "/tts_text",   10)
        self.arm_pub = self.create_publisher(String, "/arm_command", 10)
        self._pose_received_at = None
        self._gazebo = GazeboNode()
        self._gazebo.subscribe(Pose_V, "/world/combini_store/dynamic_pose/info", self._pose_cb)
        self._front_range: float | None = None
        self._scan_received_at = None
        self._clear_since = None
        self._scan_lock = threading.Lock()
        self._last_scan = None
        self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.navigation_mode = str(self.declare_parameter("navigation_mode", "replan").value)
        if self.navigation_mode not in NAVIGATION_MODES:
            raise ValueError(f"navigation_mode must be one of {NAVIGATION_MODES}, "
                             f"got '{self.navigation_mode}'")
        replan = self.navigation_mode == "replan"
        self.block_timeout = REPLAN_WAIT_S if replan else STOP_GIVE_UP_S
        self._planner = GridPlanner(LAYOUT) if replan else None
        chime = str(self.declare_parameter("chime", "auto").value).lower()
        if chime not in ("auto", "true", "false"):
            raise ValueError(f"chime must be auto, true or false, got '{chime}'")
        self.chime_enabled = replan if chime == "auto" else chime == "true"
        self.chime_pub = self.create_publisher(String, "/robot/chime", 10)
        # HTTP port: ROS param 'http_port' (> 0) > $COMBINI_BRIDGE_PORT > 5000.
        self.http_port = bridge_port(self.declare_parameter("http_port", 0).value)
        self.get_logger().info(
            f"Bridge node ready  (port {self.http_port}, Gazebo pose and corridor waypoints, "
            f"navigation_mode={self.navigation_mode}, chime={self.chime_enabled})")

    def _pose_cb(self, msg: Pose_V):
        for pose in msg.pose:
            if pose.name != "combini_robot":
                continue
            q = pose.orientation
            siny = 2.0 * (q.w * q.z + q.x * q.y)
            cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            # World -> entrance-relative odom frame of the active layout's spawn
            # (exact for 90-degree spawns: default gives x = world_y + 7, y = -world_x).
            x, y, yaw = world_to_odom(pose.position.x, pose.position.y,
                                      math.atan2(siny, cosy), SPAWN)
            with _pose_lock:
                _pose["x"] = x
                _pose["y"] = y
                _pose["yaw"] = yaw
                self._pose_received_at = time.monotonic()
            break

    def _sensors_ready(self) -> bool:
        with _pose_lock:
            pose_time = self._pose_received_at
        with self._scan_lock:
            scan_time = self._scan_received_at
        now = time.monotonic()
        return (
            pose_time is not None and now - pose_time < 2.0
            and scan_time is not None and now - scan_time < 2.0
            and self.count_publishers("/scan") == 1
        )

    def _scan_cb(self, msg: LaserScan):
        """Keep the closest valid reading in a 50 degree forward safety cone.

        replan mode: readings on known walls/fixtures count only below
        HARD_STOP_M (the planner keeps the robot clear of the layout)."""
        readings = []
        known = None
        if self._planner is not None:
            with _pose_lock:
                wx, wy, wyaw = odom_to_world(_pose["x"], _pose["y"], _pose["yaw"], SPAWN)
            c, s = math.cos(wyaw), math.sin(wyaw)
            lx, ly = wx + 0.12 * c, wy + 0.12 * s       # sim LiDAR 0.12 m ahead of centre
            known = lambda d, a: self._planner.near_static(  # noqa: E731
                lx + d * math.cos(wyaw + a), ly + d * math.sin(wyaw + a))
        for index, distance in enumerate(msg.ranges):
            angle = msg.angle_min + index * msg.angle_increment
            if abs(angle) <= 0.44:
                if distance == -math.inf:
                    readings.append(0.0)  # LaserScan's "too close" return
                elif distance == math.inf or 0.0 <= distance <= msg.range_max:
                    if known is not None and HARD_STOP_M <= distance < math.inf and known(distance, angle):
                        readings.append(math.inf)   # the known store, not an obstacle
                    else:
                        readings.append(distance)
        with self._scan_lock:
            now = time.monotonic()
            previous = self._scan_received_at
            self._scan_received_at = now if readings else None
            self._front_range = min(readings) if readings else None
            self._last_scan = (msg.angle_min, msg.angle_increment, list(msg.ranges), msg.range_max)
            if self._front_range is None or self._front_range < 0.80:
                self._clear_since = None
            elif self._clear_since is None or previous is None or now - previous > 0.75:
                self._clear_since = now

    def _obstacle_ahead(self) -> bool:
        with self._scan_lock:
            distance = self._front_range
        return distance is not None and distance < 0.65

    def navigate_to(self, destination: str, request_id: str, arrival_say: str = "") -> dict:
        global _nav_thread, _nav_cancel
        current = _nav_snapshot()
        if current["state"] in {"accepted", "moving", "cancelling"}:
            if current["request_id"] == request_id:
                return current  # idempotent retry after a lost HTTP response
            return {"ok": False, "error": "navigation_busy", "navigation": current}
        if not self._sensors_ready():
            return {"ok": False, "error": "simulator_pose_or_scan_unavailable", "navigation": current}
        target = DESTINATIONS[destination]
        with _pose_lock:
            start = (_pose["x"], _pose["y"])
        try:
            waypoints = plan_route(*start, destination)
        except ValueError as error:
            waypoints = self._replan((target["x"], target["y"])) if self._planner else None
            if not waypoints:
                return {"ok": False, "error": str(error), "navigation": current}
        _nav_cancel.set()
        if _nav_thread and _nav_thread.is_alive():
            _nav_thread.join(timeout=1.5)
        _nav_cancel.clear()
        _set_nav_status(state="accepted", destination=destination, detail=None,
                        request_id=request_id, waypoint=0, waypoint_count=len(waypoints),
                        goal_yaw=target["yaw"], route=[start, *waypoints],
                        navigation_mode=self.navigation_mode, replans=0)

        def _run():
            outcome, detail = "blocked", "controller_error"
            try:
                remaining, index, replans, waited = list(waypoints), 0, 0, 0.0
                blocked_replans = 0
                while remaining:
                    with _nav_status_lock:
                        if _nav_cancel.is_set():
                            outcome, detail = "cancelled", "stop_requested"
                            break
                        index += 1
                        _nav_status.update(state="moving", waypoint=index, updated_at=time.time())
                    wx, wy = remaining[0]
                    yaw = target["yaw"] if len(remaining) == 1 else None
                    outcome, detail = self._drive_to(wx, wy, yaw)
                    if outcome == "arrived":
                        remaining.pop(0)
                        continue
                    if self._planner is not None and (outcome, detail) == ("blocked", "path_ahead"):
                        # look-ahead: steer round early; if there is no way
                        # round, keep going (the 0.65 m safety stop still applies)
                        path = self._replan((target["x"], target["y"]))
                        if path:
                            replans += 1
                            remaining = path
                            _set_nav_status(detail="replanned_ahead", replans=replans,
                                            waypoint_count=index + len(path))
                            self.get_logger().info(
                                f"[NAV] look-ahead replan {replans} to {destination}: "
                                + " -> ".join(f"({x:.2f}, {y:.2f})" for x, y in path))
                        continue
                    if self._planner is None or (outcome, detail) != ("blocked", "front_lidar"):
                        break
                    # replan mode: plan around what is in the way
                    waited += self.block_timeout
                    blocked_replans += 1
                    if blocked_replans > MAX_REPLANS:
                        detail = "replan_limit"
                        break
                    path = None
                    while not _nav_cancel.is_set():
                        path = self._replan((target["x"], target["y"]))
                        if path or waited >= GIVE_UP_S:
                            break
                        self.cmd_pub.publish(Twist())
                        time.sleep(1.0)
                        waited += 1.0
                    if not path:
                        break                    # still blocked/front_lidar
                    replans += 1
                    remaining = path
                    with _pose_lock:
                        here = (_pose["x"], _pose["y"])
                    _set_nav_status(detail="replanned", replans=replans,
                                    waypoint_count=index + len(path), route=[here, *path])
                    self.get_logger().info(
                        f"[NAV] replan {replans} to {destination}: "
                        + " -> ".join(f"({x:.2f}, {y:.2f})" for x, y in path))
            except Exception as error:
                outcome, detail = "blocked", "controller_error"
                self.get_logger().error(f"[NAV] controller error: {error}")
            finally:
                self.cmd_pub.publish(Twist())
                with _nav_status_lock:
                    if _nav_cancel.is_set():
                        outcome, detail = "cancelled", "stop_requested"
                    _nav_status.update(state=outcome, detail=detail, updated_at=time.time())
            if outcome == "arrived" and arrival_say:
                self.tts_pub.publish(String(data=arrival_say))
            self.get_logger().info(f"[NAV] {outcome}: {destination} ({detail})")

        _nav_thread = threading.Thread(target=_run, daemon=True)
        _nav_thread.start()
        return {"ok": True, "navigation": _nav_snapshot()}

    def _chime(self, reason):
        """Ask for way: at most one chime per CHIME_INTERVAL_S."""
        now = time.monotonic()
        if not self.chime_enabled or now - self._chimed_at < CHIME_INTERVAL_S:
            return
        self._chimed_at = now
        self.chime_pub.publish(String(data=reason))

    @staticmethod
    def _approach_point(goal):
        """Point APPROACH_M before `goal` on its surveyed lane (odom), or None
        for stops on the aisle itself."""
        gx, gy = goal
        ay = AISLE["y"]
        if abs(gy - ay) < 2 * POSITION_TOLERANCE:
            return None
        return (gx, gy + math.copysign(min(APPROACH_M, abs(ay - gy)), ay - gy))

    def _replan(self, goal):
        """Grid path (odom waypoints, goal last) from the current pose to `goal`
        (odom x, y) around the current LiDAR returns; None if there is none."""
        with _pose_lock:
            x, y, yaw = _pose["x"], _pose["y"], _pose["yaw"]
        with self._scan_lock:
            scan = self._last_scan
        wx, wy, wyaw = odom_to_world(x, y, yaw, SPAWN)
        points = scan_to_points(wx, wy, wyaw, *scan) if scan else []
        points += self._swept(wx, wy, wyaw, points)
        approach = self._approach_point(goal)
        target = approach if approach is not None else goal
        if approach is not None and math.dist((x, y), approach) <= POSITION_TOLERANCE:
            return [tuple(goal)]          # already on the final approach
        tx, ty, _ = odom_to_world(target[0], target[1], 0.0, SPAWN)
        path = self._planner.plan((wx, wy), (tx, ty), points)
        if path is None and approach is not None:     # approach blocked: go direct
            approach = None
            gx, gy, _ = odom_to_world(goal[0], goal[1], 0.0, SPAWN)
            path = self._planner.plan((wx, wy), (gx, gy), points)
        if path is None:
            return None
        odom = [world_to_odom(px, py, 0.0, SPAWN)[:2] for px, py in path[:-1]]
        tail = [tuple(approach), tuple(goal)] if approach is not None else [tuple(goal)]
        return odom + tail                # exact approach point and goal

    def _swept(self, wx, wy, wyaw, points):
        """A new obstacle ahead may be a person walking towards the robot, so
        block the strip from it back towards the robot (up to SWEEP_KEEP_OUT_M
        from the robot). The plan then sidesteps at once instead of aiming at
        a point beside where the person is now."""
        c, s = math.cos(wyaw), math.sin(wyaw)
        extra = []
        for px, py in points:
            dx, dy = px - wx, py - wy
            ahead, lateral = c * dx + s * dy, -s * dx + c * dy
            if not (SWEEP_KEEP_OUT_M < ahead < LOOKAHEAD_M and abs(lateral) < 1.0) \
                    or self._planner.near_static(px, py):
                continue
            k = ahead - 0.15
            while k > SWEEP_KEEP_OUT_M:
                extra.append((wx + c * k - s * lateral, wy + s * k + c * lateral))
                k -= 0.15
        return extra

    def _unknown_obstacle_ahead(self, max_distance):
        """A LiDAR return in the corridor ahead that is not part of the layout."""
        with self._scan_lock:
            scan = self._last_scan
        if scan is None:
            return False
        with _pose_lock:
            x, y, yaw = _pose["x"], _pose["y"], _pose["yaw"]
        wx, wy, wyaw = odom_to_world(x, y, yaw, SPAWN)
        reach = min(LOOKAHEAD_M, max_distance)
        c, s = math.cos(wyaw), math.sin(wyaw)
        for px, py in scan_to_points(wx, wy, wyaw, *scan, max_range=reach + 0.2):
            dx, dy = px - wx, py - wy
            ahead, lateral = c * dx + s * dy, -s * dx + c * dy
            if 0.0 < ahead < reach and abs(lateral) < CORRIDOR_HALF_M \
                    and not self._planner.near_static(px, py):
                return True
        return False

    def _drive_to(self, tx, ty, final_yaw=None):
        """Track a lane, then turn to face the fixture at the final stop."""
        max_linear, max_angular = 0.18, 0.70
        with _pose_lock:
            initial_distance = math.hypot(tx - _pose["x"], ty - _pose["y"])
        deadline = time.monotonic() + 40.0 + 4.0 * initial_distance / max_linear
        aligning = False
        waiting_since = None
        while time.monotonic() < deadline:
            if _nav_cancel.is_set():
                return "cancelled", "stop_requested"
            if not self._sensors_ready():
                return "blocked", "pose_or_scan_unavailable"
            if waiting_since is not None:
                self.cmd_pub.publish(Twist())
                now = time.monotonic()
                if now - waiting_since >= self.block_timeout:
                    return "blocked", "front_lidar"
                with self._scan_lock:
                    clear = (self._clear_since is not None and
                             self._scan_received_at - max(waiting_since, self._clear_since) >= 1.0
                             and now - self._scan_received_at <= 0.75)
                if not clear:
                    time.sleep(0.1)
                    continue
                waiting_since = None
                with _nav_status_lock:
                    if _nav_cancel.is_set():
                        return "cancelled", "stop_requested"
                    _nav_status.update(detail=None, updated_at=time.time())
            with _pose_lock:
                dx, dy = tx - _pose["x"], ty - _pose["y"]
                yaw = _pose["yaw"]
            distance = math.hypot(dx, dy)
            if final_yaw is None and distance <= POSITION_TOLERANCE:
                return "arrived", "waypoint_reached"
            # The simulated base shifts slightly while turning. Enter final
            # alignment inside the arrival circle, with room for that drift.
            threshold = POSITION_TOLERANCE if aligning else 0.10
            aligning = final_yaw is not None and distance <= threshold
            target_heading = final_yaw if aligning else math.atan2(dy, dx)
            error = math.remainder(target_heading - yaw, 2 * math.pi)
            if aligning and abs(error) <= YAW_TOLERANCE:
                return "arrived", "goal_pose_reached"

            cmd = Twist()
            cmd.angular.z = max(-max_angular, min(max_angular, 1.5 * error))
            if not aligning and abs(error) < 0.25:
                if self._obstacle_ahead():
                    self.cmd_pub.publish(Twist())
                    self._chime("blocked")
                    waiting_since = time.monotonic()
                    with _nav_status_lock:
                        if _nav_cancel.is_set():
                            return "cancelled", "stop_requested"
                        _nav_status.update(detail="waiting_for_clearance", updated_at=time.time())
                    continue
                now = time.monotonic()
                if (self._planner is not None and now - self._lookahead_at >= LOOKAHEAD_INTERVAL_S
                        and self._unknown_obstacle_ahead(distance)):
                    self._lookahead_at = now
                    self._chime("obstacle_ahead")
                    return "blocked", "path_ahead"
                cmd.linear.x = max_linear * min(1.0, distance)
            with _nav_status_lock:
                if _nav_cancel.is_set():
                    return "cancelled", "stop_requested"
                self.cmd_pub.publish(cmd)
            time.sleep(0.1)
        return "timeout", "waypoint_timeout"

    def stop(self, request_id: str | None = None) -> dict:
        with _nav_status_lock:
            current = dict(_nav_status)
            if request_id and current["request_id"] and request_id != current["request_id"]:
                return {"ok": False, "error": "request_id_mismatch", "navigation": current}
            if current["state"] not in {"accepted", "moving", "cancelling"}:
                return {"ok": True, "navigation": current}
            _nav_cancel.set()
            _nav_status.update(state="cancelling", detail="stop_requested", updated_at=time.time())
        self.cmd_pub.publish(Twist())
        return {"ok": True, "navigation": _nav_snapshot()}


# ── HTTP handler ──────────────────────────────────────────────────────────────
_node: BridgeNode | None = None

GESTURE_ACTIONS = {
    "wave_right", "wave_left", "wave",
    "point_right", "point_left",
    "raise_both", "lower_both",
    "bow", "greet", "call_staff",
}

MOVE_CMDS = {
    "move_forward": ( 0.3, 0.0),
    "move_back":    (-0.3, 0.0),
    "turn_left":    ( 0.0, 0.6),
    "turn_right":   ( 0.0,-0.6),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _reply(self, data: dict, code: int = 200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/status"}:
            with _pose_lock:
                p = dict(_pose)
            navigation = _nav_snapshot()
            requested = parse_qs(parsed.query).get("request_id", [None])[0]
            if requested and requested != navigation.get("request_id"):
                self._reply({"ok": False, "error": "unknown_request_id"}, 404)
                return
            self._reply({"ok": True, "pose": p, "navigation": navigation,
                         "navigation_mode": _node.navigation_mode,
                         "chime": _node.chime_enabled,
                         "destinations": sorted(DESTINATIONS)})
        else:
            self._reply({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/command":
            self._reply({"ok": False, "error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._reply({"ok": False, "error": "invalid JSON"}, 400)
            return
        action = data.get("action", "")
        say    = data.get("say", "")

        if say:
            _node.tts_pub.publish(String(data=say))

        if action in GESTURE_ACTIONS:
            _node.arm_pub.publish(String(data=action))

        elif action in MOVE_CMDS:
            if _nav_snapshot()["state"] in {"accepted", "moving", "cancelling"}:
                self._reply({"ok": False, "error": "navigation_busy"}, 409)
                return
            lx, az = MOVE_CMDS[action]
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = lx, az
            _node.cmd_pub.publish(cmd)
            time.sleep(0.4)
            _node.cmd_pub.publish(Twist())

        elif action == "stop":
            result = _node.stop(data.get("request_id"))
            if not result.get("ok"):
                self._reply(result, 409)
                return

        elif action == "navigate":
            destination = data.get("destination")
            if destination not in DESTINATIONS:
                self._reply({"ok": False, "error": "unknown destination"}, 400)
                return
            request_id = str(data.get("request_id") or uuid.uuid4())
            existing = _nav_snapshot()
            # An HTTP retry with the same ID must be idempotent even if the
            # controller has already reached a terminal state.
            if existing.get("request_id") == request_id:
                self._reply({"ok": True, "pose": dict(_pose), "navigation": existing})
                return
            result = _node.navigate_to(destination, request_id, str(data.get("arrival_say", "")))
            if not result.get("ok"):
                self._reply(result, 409)
                return

        with _pose_lock:
            p = dict(_pose)
        self._reply({"ok": True, "pose": p, "navigation": _nav_snapshot()})


def _http_server(port):
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main(args=None):
    global _node
    rclpy.init(args=args)
    _node = BridgeNode()
    threading.Thread(target=_http_server, args=(_node.http_port,), daemon=True).start()
    try:
        rclpy.spin(_node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        _node.destroy_node()
        rclpy.try_shutdown()   # SIGINT may already have shut the context down


if __name__ == "__main__":
    main()
