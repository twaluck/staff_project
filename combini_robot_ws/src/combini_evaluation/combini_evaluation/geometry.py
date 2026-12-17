"""2-D clearance geometry for ground-truth safety metrics (world frame).

ROBOT_FOOTPRINT is the robot's widest horizontal extent: base length 0.46 m
(x) and 0.57 m width (y) including the shoulder servos/upper arms
(shoulder joints at +/-0.225 m with 0.06 m spheres), centred on
base_footprint. Clearance = Euclidean gap between shapes, 0 when overlapping.
"""
import math

ROBOT_FOOTPRINT = (0.46, 0.57)


def rect_corners(cx, cy, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    return [(cx + c * a - s * b, cy + s * a + c * b)
            for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _seg_point(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    denom = ax * ax + ay * ay
    u = 0.0 if denom == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / denom))
    return math.hypot(p[0] - (a[0] + u * ax), p[1] - (a[1] + u * ay))


def _inside(p, poly):
    """Point in convex polygon (either winding)."""
    sign = 0
    for a, b in zip(poly, poly[1:] + poly[:1]):
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(cross) < 1e-12:
            continue
        if sign == 0:
            sign = 1 if cross > 0 else -1
        elif (cross > 0) != (sign > 0):
            return False
    return True


def _separated(p, q):
    """Separating axis test for two convex polygons."""
    for poly in (p, q):
        for a, b in zip(poly, poly[1:] + poly[:1]):
            nx, ny = a[1] - b[1], b[0] - a[0]
            pa = [nx * x + ny * y for x, y in p]
            qa = [nx * x + ny * y for x, y in q]
            if max(pa) < min(qa) or max(qa) < min(pa):
                return True
    return False


def polygon_distance(p, q):
    if not _separated(p, q):
        return 0.0
    best = math.inf
    for poly, other in ((p, q), (q, p)):
        for v in poly:
            for a, b in zip(other, other[1:] + other[:1]):
                best = min(best, _seg_point(v, a, b))
    return best


def point_polygon_distance(pt, poly):
    if _inside(pt, poly):
        return 0.0
    return min(_seg_point(pt, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))


def robot_polygon(x, y, yaw, footprint=ROBOT_FOOTPRINT):
    return rect_corners(x, y, yaw, *footprint)


def box_polygon(box):
    """Collision box dict from *_semantic.json: center [x,y,z], size [sx,sy,sz], yaw."""
    (cx, cy), (sx, sy) = box["center"][:2], box["size"][:2]
    return rect_corners(cx, cy, box.get("yaw", 0.0), sx, sy)


def fixture_clearance(robot_poly, box_polys):
    return min((polygon_distance(robot_poly, b) for b in box_polys), default=math.inf)


def pedestrian_clearance(robot_poly, peds, radius):
    """Min gap between the robot footprint and pedestrian discs."""
    return min((max(0.0, point_polygon_distance((p[0], p[1]), robot_poly) - radius)
                for p in peds), default=math.inf)
