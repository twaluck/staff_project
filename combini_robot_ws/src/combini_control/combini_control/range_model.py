"""Pure-Python model that turns a small gpu_lidar ray grid into one range reading.

No ROS imports here so it can be unit-tested without a simulator.

The simulated ToF / ultrasonic sensors (combini_description/urdf/sensors.xacro)
are gpu_lidar grids of h x v rays spanning +-half_fov in azimuth and
elevation. A real VL53L0X / HC-SR04 reports a single distance: roughly the
closest target with enough return energy inside its cone. We model that as:

  0. work on the per-ray hit points gz publishes on <topic>/points
     (PointCloud2 over the bridge) -- NOT on the bridged LaserScan, because
     ros_gz_bridge's LaserScan conversion keeps only the first (lowest) row
     of a multi-row gpu_lidar, which for these sensors is the floor row,
  1. drop rays outside the circular cone (grid corners),
  2. drop rays whose hit point lies on the floor plane (optional; real sensors
     mostly do not report the floor at grazing incidence -- this is an
     explicit modelling assumption, see ``reject_floor``),
  3. take the closest remaining return in [min_range, max_range],
  4. add zero-mean Gaussian noise sigma(r) = hypot(sigma_abs, sigma_rel * r)
     (datasheet-level accuracy), clamp to [min_range, max_range].

Output follows REP 117: +inf = nothing in range, -inf = closer than min_range.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from combini_control.urdf_utils import Kinematics

# Datasheet-level noise / radiation type per sensor family.
#   VL53L0X: ~3 % ranging accuracy (1 sigma, indoor), 940 nm laser  -> INFRARED
#   HC-SR04: ~3 mm resolution, ~1 cm + 1 % typical error            -> ULTRASOUND
SENSOR_FAMILIES = {
    'tof': {'sigma_abs': 0.005, 'sigma_rel': 0.03, 'radiation': 'infrared'},
    'ultrasonic': {'sigma_abs': 0.010, 'sigma_rel': 0.01, 'radiation': 'ultrasound'},
}


@dataclass
class RaySensorSpec:
    """Geometry of one simulated range sensor, parsed from the URDF."""

    name: str                 # gz sensor name, e.g. tof_front
    kind: str                 # 'tof' | 'ultrasonic'
    topic: str                # gz sensor topic, e.g. /tof/front (points on <topic>/points)
    frame_id: str             # URDF link, e.g. front_tof_link
    h_samples: int
    v_samples: int
    h_min: float
    h_max: float
    v_min: float
    v_max: float
    min_range: float
    max_range: float
    mount_z: float = 0.0      # sensor origin height above base_footprint (m)
    # 3x3 rotation sensor -> base_footprint (row-major), identity by default
    mount_rot: list = field(default_factory=lambda: [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])

    @property
    def half_fov(self) -> float:
        return max(abs(self.h_min), abs(self.h_max), abs(self.v_min), abs(self.v_max))

    @property
    def range_topic(self) -> str:
        return '/range/' + self.topic.strip('/').replace('/', '_')

    def angles(self):
        """(azimuth, elevation) arrays in gz LaserScan order (row-major by elevation)."""
        az = np.linspace(self.h_min, self.h_max, self.h_samples) if self.h_samples > 1 \
            else np.array([0.5 * (self.h_min + self.h_max)])
        el = np.linspace(self.v_min, self.v_max, self.v_samples) if self.v_samples > 1 \
            else np.array([0.5 * (self.v_min + self.v_max)])
        el_grid, az_grid = np.meshgrid(el, az, indexing='ij')
        return az_grid.ravel(), el_grid.ravel()


# ── URDF parsing ────────────────────────────────────────────────────────────

def _text(el, path, default=None):
    found = el.find(path)
    return found.text.strip() if found is not None and found.text else default


def parse_range_sensors(robot_description: str) -> list[RaySensorSpec]:
    """Find every gpu_lidar whose topic is tof/<side> or ultrasonic/<side>."""
    root = ET.fromstring(robot_description)
    kinematics = Kinematics(root)
    specs = []
    for gz in root.findall('gazebo'):
        link = gz.get('reference')
        for sensor in gz.findall('sensor'):
            if sensor.get('type') not in ('gpu_lidar', 'lidar', 'gpu_ray', 'ray'):
                continue
            topic = _text(sensor, 'topic', '')
            kind = topic.strip('/').split('/')[0]
            if kind not in SENSOR_FAMILIES:
                continue
            lidar = sensor.find('lidar')
            if lidar is None:
                lidar = sensor.find('ray')
            hor = lidar.find('scan/horizontal')
            ver = lidar.find('scan/vertical')
            spec = RaySensorSpec(
                name=sensor.get('name'), kind=kind, topic='/' + topic.strip('/'),
                frame_id=_text(sensor, 'gz_frame_id', link),
                h_samples=int(_text(hor, 'samples', '1')),
                v_samples=int(_text(ver, 'samples', '1')) if ver is not None else 1,
                h_min=float(_text(hor, 'min_angle', '0')),
                h_max=float(_text(hor, 'max_angle', '0')),
                v_min=float(_text(ver, 'min_angle', '0')) if ver is not None else 0.0,
                v_max=float(_text(ver, 'max_angle', '0')) if ver is not None else 0.0,
                min_range=float(_text(lidar, 'range/min', '0')),
                max_range=float(_text(lidar, 'range/max', 'inf')),
            )
            pos, rot = kinematics.link_pose(link)
            spec.mount_z = float(pos[2])
            spec.mount_rot = rot.tolist()
            specs.append(spec)
    return sorted(specs, key=lambda s: s.topic)


# ── Measurement model ───────────────────────────────────────────────────────

def points_from_ranges(spec: RaySensorSpec, ranges) -> np.ndarray:
    """Convert a gz LaserScan range grid (row-major by elevation) to sensor-frame xyz.

    Mirrors what gz publishes on <topic>/points; used by tests and as a
    fallback when only ranges are available.
    """
    az, el = spec.angles()
    r = np.asarray(ranges, dtype=float)
    dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    with np.errstate(invalid='ignore'):
        return r[:, None] * dirs


class RangeModel:
    """Ray-grid hit points (sensor frame) -> single REP-117 range for one sensor."""

    def __init__(self, spec: RaySensorSpec, *, noise: bool = True, seed: int = 0,
                 reject_floor: bool = True, floor_margin: float = 0.03,
                 sigma_abs: float | None = None, sigma_rel: float | None = None):
        self.spec = spec
        family = SENSOR_FAMILIES[spec.kind]
        self.sigma_abs = family['sigma_abs'] if sigma_abs is None else sigma_abs
        self.sigma_rel = family['sigma_rel'] if sigma_rel is None else sigma_rel
        self.noise = noise
        self.reject_floor = reject_floor
        self.floor_margin = floor_margin
        self.rng = np.random.default_rng(seed)
        self._rot_z = np.asarray(spec.mount_rot, dtype=float)[2]  # row giving base z
        self._cos_half_fov = math.cos(spec.half_fov) - 1e-6

    def sigma(self, r: float) -> float:
        return math.hypot(self.sigma_abs, self.sigma_rel * r)

    def measure_points(self, points) -> float:
        """Reported range from an (N, 3) array of hit points in the sensor frame.

        Non-hits are +inf (as gz publishes them); a ray closer than the
        near clip gives -inf along its direction (x = -inf for forward rays).
        """
        spec = self.spec
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        too_close = np.isneginf(p[:, 0])
        finite = np.all(np.isfinite(p), axis=1)
        r = np.full(len(p), np.inf)
        r[finite] = np.linalg.norm(p[finite], axis=1)
        valid = finite & (r >= spec.min_range) & (r <= spec.max_range)
        with np.errstate(invalid='ignore', divide='ignore'):
            in_cone = np.where(finite, p[:, 0] / np.where(r > 0, r, 1.0), 1.0) \
                >= self._cos_half_fov
        valid &= in_cone
        too_close |= finite & (r < spec.min_range) & in_cone
        if self.reject_floor:
            # Hit height above the floor plane (base_footprint z = 0 on flat ground).
            hit_z = spec.mount_z + np.where(finite[:, None], p, 0.0) @ self._rot_z
            valid &= hit_z > self.floor_margin
        if np.any(too_close):
            return -math.inf
        if not np.any(valid):
            return math.inf
        closest = float(np.min(r[valid]))
        if self.noise:
            closest += float(self.rng.normal(0.0, self.sigma(closest)))
        return min(max(closest, spec.min_range), spec.max_range)

    def measure(self, ranges) -> float:
        """Convenience: reported range from a full gz range grid."""
        return self.measure_points(points_from_ranges(self.spec, ranges))
