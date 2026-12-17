"""Deterministic kinematic customer model (pure python; no ROS).

Each pedestrian is advanced in simulation time by `step(t, dt, robot_xy)`.
Given the same scenario, seed and robot trajectory, the motion is identical
run to run. Behaviours:

  waypoint  walk the polyline at `speed`; `mode` once (stop at the end),
            pingpong (back and forth, default) or loop (closed polygon).
  stand     browse at waypoints[0] with a small seeded sway.
  cross     wait at waypoints[0] until the robot comes within
            `trigger_distance` of `trigger_point` (default: middle of the
            crossing), then walk the polyline once.

`react_to_robot: true` adds a simple yielding reaction: while the robot is
ahead (0 < ahead < avoid_radius, |lateral| < 1 m) the pedestrian shifts up to
`avoid_offset` metres sideways, away from the robot, at <= 0.6 m/s.

`contact_avoidance` (default true) makes every moving customer physically
plausible even when they do not yield. Customers are teleported, not
simulated, so without it a scripted customer walks straight through the
robot. With it:
  * a non-yielding (distracted) customer notices the robot late, at
    `notice_distance` (default 1.5 m) ahead, and sidesteps like a yielding
    one;
  * a step that would bring the customer within CONTACT_DISTANCE of the robot
    centre while approaching it is cancelled: the customer pauses ("blocked")
    until the robot moves or the sidestep opens a way past.
`hears_chime` (default true): when the robot chimes (hear_chime()) within
HEARING_RANGE, a walking customer looks up after REACTION_S and, for
ALERT_S, yields like a react_to_robot customer (notices the robot at
avoid_radius, 2 m, and steps aside early). Standing (browsing) customers do
not move for it: the robot goes round them.
Set `contact_avoidance: false` to reproduce runs from before 2026-12-17
(benchmark v1/v2), where customers could overlap the robot.

Seeded randomness (random.Random(f"{seed}:{name}")): speed is scaled by
1 + U(-jitter, jitter); start_delay is increased by U(0, 10 * jitter) s;
the stand sway phase is U(0, 2 pi).
"""
import math
import random
from dataclasses import dataclass

MODES = ("once", "pingpong", "loop")
SIDESTEP_RATE = 0.6   # m/s, lateral speed while yielding
CONTACT_DISTANCE = 0.62  # m, centre to centre: robot circumscribed radius 0.37 + person 0.25
HEARING_RANGE = 6.0      # m, the chime is soft
REACTION_S = 0.6         # s, look up after hearing it
ALERT_S = 8.0            # s, then stay aware of the robot for this long


@dataclass
class PedState:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    state: str


def _polyline(points, closed):
    pts = list(points) + ([points[0]] if closed else [])
    segs, total = [], 0.0
    for a, b in zip(pts, pts[1:]):
        length = math.dist(a, b)
        segs.append((a, b, length, total))
        total += length
    return segs, total


def _point_at(segs, s):
    """Position and unit tangent at arc length s (clamped to the path)."""
    usable = [seg for seg in segs if seg[2] > 0]
    if not usable:
        return (segs[0][0] if segs else (0.0, 0.0)), (1.0, 0.0)
    for a, b, length, start in usable:
        if s <= start + length or (a, b, length, start) == usable[-1]:
            u = min(max((s - start) / length, 0.0), 1.0)
            tx, ty = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])), (tx, ty)


class Pedestrian:
    def __init__(self, spec, seed=0):
        self.spec = spec
        self.name = spec["name"]
        self.behavior = spec.get("behavior", "waypoint")
        mode = spec.get("mode")
        if mode is None:
            mode = "loop" if spec.get("loop") else "pingpong"
        if self.behavior == "cross":
            mode = "once"
        if mode not in MODES:
            raise ValueError(f"pedestrian {self.name}: mode must be one of {MODES}")
        self.mode = mode
        rng = random.Random(f"{seed}:{self.name}")
        jitter = float(spec.get("jitter", 0.1))
        self.speed = float(spec.get("speed", 1.0)) * (1.0 + rng.uniform(-jitter, jitter))
        self.start_delay = float(spec.get("start_delay", 0.0)) + rng.uniform(0.0, 10.0 * jitter)
        self.phase = rng.uniform(0.0, 2.0 * math.pi)
        self.waypoints = [tuple(map(float, p)) for p in spec["waypoints"]]
        self.segs, self.length = _polyline(self.waypoints, self.mode == "loop")
        tp = spec.get("trigger_point")
        if tp is None and len(self.waypoints) >= 2:
            tp = ((self.waypoints[0][0] + self.waypoints[-1][0]) / 2,
                  (self.waypoints[0][1] + self.waypoints[-1][1]) / 2)
        self.trigger_point = tuple(tp) if tp is not None else None
        self.trigger_distance = float(spec.get("trigger_distance", 2.5))
        self.react = bool(spec.get("react_to_robot", False))
        self.avoid_offset = float(spec.get("avoid_offset", 0.7))
        self.avoid_radius = float(spec.get("avoid_radius", 2.0))
        self.contact = bool(spec.get("contact_avoidance", True))
        self.notice_distance = float(spec.get("notice_distance", 1.5))
        self.hears = bool(spec.get("hears_chime", True))
        self.alert_from = self.alert_until = -math.inf
        self.yaw0 = float(spec.get("yaw", 0.0))
        # dynamic state
        self.s = 0.0
        self.direction = 1.0
        self.offset = 0.0
        self.started_at = None
        if self.segs:
            _, (tx, ty) = _point_at(self.segs, 0.0)
            self.heading = math.atan2(ty, tx)
        else:
            self.heading = self.yaw0
        self.last = None

    # ------------------------------------------------------------------
    def hear_chime(self, t, robot):
        """The robot chimed at time t from `robot` (x, y). Returns True if heard."""
        if not self.hears or self.behavior == "stand" or robot is None or self.last is None:
            return False
        if math.dist((self.last.x, self.last.y), robot) > HEARING_RANGE:
            return False
        if not self.alert_from <= t <= self.alert_until:
            self.alert_from = t + REACTION_S
        self.alert_until = t + REACTION_S + ALERT_S
        return True

    def aware(self, t):
        return self.react or self.alert_from <= t <= self.alert_until

    def _started(self, t, robot):
        if self.started_at is not None:
            return True
        if self.behavior == "cross":
            if robot is None or self.trigger_point is None:
                return False
            if math.dist(robot, self.trigger_point) > self.trigger_distance:
                return False
        elif t < self.start_delay:
            return False
        self.started_at = t
        return True

    def _advance(self, dt):
        """Move along the path; returns the signed distance travelled."""
        if self.length <= 0:
            return 0.0
        before = self.s
        self.s += self.direction * self.speed * dt
        if self.mode == "loop":
            self.s %= self.length
            return self.speed * dt
        if self.mode == "once":
            self.s = min(self.s, self.length)
        else:  # pingpong
            if self.s >= self.length:
                self.s = 2 * self.length - self.s
                self.direction = -1.0
            elif self.s <= 0.0:
                self.s = -self.s
                self.direction = 1.0
        return abs(self.s - before)

    def step(self, t, dt, robot=None):
        """State at sim time t after advancing by dt. robot = (x, y) world or None."""
        if self.behavior == "stand":
            x0, y0 = self.waypoints[0]
            sway = 0.03 * math.sin(0.5 * t + self.phase)
            yaw = self.yaw0 + 0.2 * math.sin(0.3 * t + self.phase)
            x, y = x0 + sway * -math.sin(self.yaw0), y0 + sway * math.cos(self.yaw0)
            return self._finish(PedState(x, y, yaw, 0.0, 0.0, "standing"), dt)

        saved = (self.s, self.direction, self.offset)
        state = "waiting"
        if self._started(t, robot):
            moved = self._advance(dt)
            done = self.mode == "once" and self.s >= self.length
            state = "done" if done else ("walking" if moved > 0 else "waiting")
        (px, py), (tx, ty) = _point_at(self.segs, self.s)
        tx, ty = tx * self.direction, ty * self.direction
        if state == "walking":
            self.heading = math.atan2(ty, tx)

        # yielding: lateral offset towards the side away from the robot
        target = 0.0
        if (self.react or self.contact) and robot is not None and state == "walking":
            dx, dy = robot[0] - px, robot[1] - py
            ahead = dx * tx + dy * ty
            lateral = -dx * ty + dy * tx          # + = robot on the pedestrian's left
            radius = self.avoid_radius if self.aware(t) else self.notice_distance
            if 0.0 < ahead < radius and abs(lateral) < 1.0:
                target = -self.avoid_offset if lateral >= 0 else self.avoid_offset
        step = SIDESTEP_RATE * dt
        self.offset += max(-step, min(step, target - self.offset))
        if abs(self.offset) > 1e-6 and target != 0.0:
            state = "yielding"
        nx, ny = -ty, tx                           # left normal
        x, y = px + self.offset * nx, py + self.offset * ny
        if (self.contact and robot is not None and self.last is not None
                and state in ("walking", "yielding")):
            new_d = math.dist((x, y), robot)
            if new_d < CONTACT_DISTANCE and new_d < math.dist((self.last.x, self.last.y), robot):
                # would walk into the robot: hold this tick
                self.s, self.direction, self.offset = saved
                x, y, state = self.last.x, self.last.y, "blocked"
        return self._finish(PedState(x, y, self.heading, 0.0, 0.0, state), dt)

    def _finish(self, ped, dt):
        if self.last is not None and dt > 0:
            ped.vx = (ped.x - self.last.x) / dt
            ped.vy = (ped.y - self.last.y) / dt
        self.last = ped
        return ped
