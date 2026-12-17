"""Occupancy-grid replanner for the guidance controller (navigation_mode 'replan').

Pure Python + numpy, no ROS, so it can be unit-tested. Everything is in the
Gazebo world frame of the store layout (combini_simulation/config/layouts):

* static map: the store's interior (walls) and its fixtures, rasterised from
  the layout YAML. Scenario obstacles (boxes, customers) are deliberately
  NOT included: the robot must find them with its sensors;
* dynamic obstacles: points (e.g. LiDAR returns in world coordinates) passed
  to plan();
* cost: cells closer than LETHAL to an obstacle are forbidden (≈ the robot's
  circumscribed radius, so it can also turn in place); between LETHAL and
  COMFORT the cost rises towards the obstacle, which keeps paths central;
* search: 8-connected A* from start to goal, then line-of-sight shortcutting
  to a few waypoints that the controller's point-to-point follower can drive.

Start and goal often lie inside the inflated band (the robot stands in front
of a shelf, or right next to the obstacle that blocked it). Inflated (not
occupied) cells within ESCAPE of the start or goal are therefore allowed at
a high cost; occupied cells never are.
"""
import heapq
import math

import numpy as np

RESOLUTION = 0.10      # m per cell
LETHAL = 0.36          # m; robot footprint 0.46 x 0.57 m -> circumscribed radius 0.366 m
COMFORT = 0.90         # m; beyond this distance an obstacle adds no cost
COST_WEIGHT = 4.0      # extra cost per metre at the LETHAL edge (relative to free = 1)
ESCAPE = 0.45          # m; inflated cells allowed this close to start/goal
OBSTACLE_RADIUS = 0.20 # m; each dynamic obstacle point blocks this disc: with LETHAL,
                       # detours pass >= 0.56 m from what the LiDAR saw, which keeps
                       # the obstacle out of the controller's +-25 deg / 0.65 m stop cone
SHORTCUT_CLEARANCE = 0.50  # m; shortcuts keep at least min(this, A* path clearance)


def _rect_mask(xs, ys, cx, cy, yaw, sx, sy, pad):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xs - cx, ys - cy
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return (np.abs(u) <= sx / 2 + pad) & (np.abs(v) <= sy / 2 + pad)


class GridPlanner:
    def __init__(self, layout, resolution=RESOLUTION, margin=0.5):
        walls = layout["walls"]
        half_t = float(walls.get("thickness", 0.2)) / 2
        self.res = resolution
        self.x0 = float(walls["x_min"]) - margin
        self.y0 = float(walls["y_min"]) - margin
        self.nx = int(math.ceil((float(walls["x_max"]) + margin - self.x0) / resolution))
        self.ny = int(math.ceil((float(walls["y_max"]) + margin - self.y0) / resolution))
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        self._xs = self.x0 + (ix + 0.5) * resolution
        self._ys = self.y0 + (iy + 0.5) * resolution
        inside = ((self._xs > float(walls["x_min"]) + half_t) & (self._xs < float(walls["x_max"]) - half_t)
                  & (self._ys > float(walls["y_min"]) + half_t) & (self._ys < float(walls["y_max"]) - half_t))
        occupied = ~inside
        for fixture in layout.get("fixtures", []):
            x, y, yaw = (list(fixture["pose"]) + [0.0, 0.0, 0.0])[:3]
            sx, sy = fixture["size"][:2]
            occupied |= _rect_mask(self._xs, self._ys, x, y, yaw, sx, sy, resolution / 2)
        self.static = occupied
        r = int(math.ceil(COMFORT / resolution))
        self._offsets = [(dx, dy, math.hypot(dx, dy) * resolution)
                         for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                         if math.hypot(dx, dy) * resolution <= COMFORT]
        self._offsets.sort(key=lambda o: o[2])

    # ── grid helpers ───────────────────────────────────────────────────────
    def cell(self, x, y):
        return int((x - self.x0) // self.res), int((y - self.y0) // self.res)

    def centre(self, i, j):
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def _inside(self, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny

    def near_static(self, x, y, radius=0.15):
        """True if (x, y) is within ~radius of a wall or fixture of the layout
        (i.e. a LiDAR return there is the known store, not a new obstacle)."""
        i, j = self.cell(x, y)
        r = int(math.ceil(radius / self.res))
        window = self.static[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
        return (not self._inside(i, j)) or bool(window.any())

    def occupancy(self, obstacles=()):
        occ = self.static.copy()
        r = int(math.ceil(OBSTACLE_RADIUS / self.res))
        for x, y in obstacles:
            i, j = self.cell(x, y)
            occ[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = True
        return occ

    def distance_field(self, occ):
        """Distance [m] from each cell centre to the nearest occupied cell, capped at COMFORT."""
        dist = np.full(occ.shape, COMFORT)
        for dx, dy, d in reversed(self._offsets):   # far to near: nearer offsets overwrite
            shifted = np.zeros_like(occ)
            xs = slice(max(dx, 0), occ.shape[0] + min(dx, 0))
            xd = slice(max(-dx, 0), occ.shape[0] + min(-dx, 0))
            ys = slice(max(dy, 0), occ.shape[1] + min(dy, 0))
            yd = slice(max(-dy, 0), occ.shape[1] + min(-dy, 0))
            shifted[xd, yd] = occ[xs, ys]
            dist[shifted] = np.minimum(dist[shifted], d)
        return dist

    # ── planning ───────────────────────────────────────────────────────────
    def plan(self, start, goal, obstacles=()):
        """Waypoints (world x, y) from start to goal, goal last; None if blocked.

        `obstacles` are extra blocked points (e.g. current LiDAR returns)."""
        occ = self.occupancy(obstacles)
        dist = self.distance_field(occ)
        si, sj = self.cell(*start)
        gi, gj = self.cell(*goal)
        if not (self._inside(si, sj) and self._inside(gi, gj)) or occ[gi, gj]:
            return None
        cost = np.where(dist < LETHAL, np.inf,
                        1.0 + COST_WEIGHT * np.clip((COMFORT - dist) / (COMFORT - LETHAL), 0.0, 1.0))
        escape = (np.hypot(self._xs - start[0], self._ys - start[1]) <= ESCAPE) | \
                 (np.hypot(self._xs - goal[0], self._ys - goal[1]) <= ESCAPE)
        cost[escape & ~occ & np.isinf(cost)] = 1.0 + 2 * COST_WEIGHT
        cost[occ] = np.inf
        cells = self._astar(cost, (si, sj), (gi, gj))
        if cells is None:
            return None
        points = [tuple(start)] + [self.centre(i, j) for i, j in cells[1:-1]] + [tuple(goal)]
        return self._shortcut(points, dist, occ)[1:]

    def _astar(self, cost, start, goal):
        nx, ny = self.nx, self.ny
        flat = cost.ravel().tolist()
        s, g = start[0] * ny + start[1], goal[0] * ny + goal[1]
        if math.isinf(flat[s]):
            flat[s] = 1.0 + 2 * COST_WEIGHT     # never trap the robot where it stands
        gx, gy = goal
        best = {s: 0.0}
        parent = {s: None}
        heap = [(0.0, s)]
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
        done = set()
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == g:
                path = []
                while cur is not None:
                    path.append(divmod(cur, ny))
                    cur = parent[cur]
                return path[::-1]
            if cur in done:
                continue
            done.add(cur)
            ci, cj = divmod(cur, ny)
            base = best[cur]
            c0 = flat[cur]
            for di, dj, length in steps:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                nxt = ni * ny + nj
                c1 = flat[nxt]
                if math.isinf(c1) or nxt in done:
                    continue
                if di and dj and (math.isinf(flat[ci * ny + nj]) or math.isinf(flat[ni * ny + cj])):
                    continue                     # no corner cutting
                new = base + length * (c0 + c1) / 2
                if new < best.get(nxt, math.inf):
                    best[nxt] = new
                    parent[nxt] = cur
                    heapq.heappush(heap, (new + math.hypot(ni - gx, nj - gy), nxt))
        return None

    def _segment_clearance(self, a, b, dist, occ):
        n = max(2, int(math.dist(a, b) / (self.res / 2)) + 1)
        lowest = math.inf
        for k in range(n + 1):
            x = a[0] + (b[0] - a[0]) * k / n
            y = a[1] + (b[1] - a[1]) * k / n
            i, j = self.cell(x, y)
            if not self._inside(i, j) or occ[i, j]:
                return -1.0
            lowest = min(lowest, float(dist[i, j]))
        return lowest

    def _shortcut(self, points, dist, occ):
        """Greedy line-of-sight simplification that never loses clearance below
        min(SHORTCUT_CLEARANCE, the clearance the A* path had there)."""
        if len(points) <= 2:
            return points
        clear = [float(dist[self.cell(*p)]) for p in points]
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1:
                need = min(SHORTCUT_CLEARANCE, min(clear[i + 1:j]))
                if self._segment_clearance(points[i], points[j], dist, occ) >= need - 1e-9:
                    break
                j -= 1
            out.append(points[j])
            i = j
        return out


SELF_RADIUS = 0.33     # m; returns this close to the robot centre are the robot itself


def scan_to_points(x, y, yaw, angle_min, angle_increment, ranges, range_max,
                   lidar_offset=(0.12, 0.0), max_range=3.0):
    """LaserScan returns -> world points, given the robot's world pose.

    Only returns closer than max_range are kept: far customers will have
    moved by the time the robot gets there. Returns within SELF_RADIUS of the
    robot centre (its own body, or something already touching it) are
    dropped so that they cannot wall the robot in."""
    c, s = math.cos(yaw), math.sin(yaw)
    lx = x + c * lidar_offset[0] - s * lidar_offset[1]
    ly = y + s * lidar_offset[0] + c * lidar_offset[1]
    limit = min(max_range, range_max)
    points = []
    for k, r in enumerate(ranges):
        if not (0.05 < r <= limit) or math.isinf(r) or math.isnan(r):
            continue
        a = yaw + angle_min + k * angle_increment
        px, py = lx + r * math.cos(a), ly + r * math.sin(a)
        if math.hypot(px - x, py - y) > SELF_RADIUS:
            points.append((px, py))
    return points
