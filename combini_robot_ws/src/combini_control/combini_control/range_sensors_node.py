#!/usr/bin/env python3
"""combini_control.range_sensors_node — simulated ToF / ultrasonic → sensor_msgs/Range.

Subscribes to the bridged gpu_lidar grids as sensor_msgs/PointCloud2 on
/tof/<side>/points and /ultrasonic/<side>/points and publishes one REP-117
sensor_msgs/Range per sensor on /range/tof_<side>, /range/ultrasonic_<side>.

Why point clouds and not the LaserScan: ros_gz_bridge converts a multi-row
gz LaserScan to sensor_msgs/LaserScan by keeping only the first row
(verified: 5 of 25 ToF rays), and that row is the lowest one, which mostly
sees the floor. The PointCloud2 carries every ray (inf for no return).

Sensor geometry (topics, frames, ray grid, min/max range, mount height) is
parsed from the ``robot_description`` parameter, or from the
/robot_description topic published by robot_state_publisher if the parameter
is empty, so the xacro stays the single source of truth.

Parameters:
  noise (bool, true)         add datasheet-level Gaussian noise (see range_model)
  seed (int, 0)              RNG seed; sensor i uses seed + i (reproducible runs)
  reject_floor (bool, true)  ignore rays that hit the floor plane
  floor_margin (double, 0.03) hit height (m) below which a return counts as floor
                             (0.03 m: a 1 cm floor mat is floor, a 3 cm+ object is not)
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
import numpy as np
from sensor_msgs.msg import PointCloud2, Range
from std_msgs.msg import String

from combini_control.range_model import SENSOR_FAMILIES, RangeModel, parse_range_sensors

RADIATION = {'ultrasound': Range.ULTRASOUND, 'infrared': Range.INFRARED}


class RangeSensorsNode(Node):
    def __init__(self):
        super().__init__('range_sensors_node')
        self.declare_parameter('robot_description', '')
        self.declare_parameter('noise', True)
        self.declare_parameter('seed', 0)
        self.declare_parameter('reject_floor', True)
        self.declare_parameter('floor_margin', 0.03)
        self._started = False
        urdf = self.get_parameter('robot_description').value
        if urdf:
            self._setup(urdf)
        else:
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self._desc_sub = self.create_subscription(
                String, '/robot_description', lambda m: self._setup(m.data), latched)
            self.get_logger().info('Waiting for /robot_description ...')

    def _setup(self, urdf: str):
        if self._started:
            return
        self._started = True
        specs = parse_range_sensors(urdf)
        if not specs:
            self.get_logger().warn('No ToF / ultrasonic gpu_lidar sensors in robot_description '
                                   '(range_sensors:=false?) — nothing to republish.')
            return
        noise = self.get_parameter('noise').value
        seed = int(self.get_parameter('seed').value)
        reject_floor = self.get_parameter('reject_floor').value
        margin = float(self.get_parameter('floor_margin').value)
        self._outputs = []
        for index, spec in enumerate(specs):
            model = RangeModel(spec, noise=noise, seed=seed + index,
                               reject_floor=reject_floor, floor_margin=margin)
            pub = self.create_publisher(Range, spec.range_topic, 10)
            self.create_subscription(
                PointCloud2, spec.topic + '/points',
                lambda msg, m=model, p=pub: self._on_cloud(msg, m, p),
                qos_profile_sensor_data)
            self._outputs.append((spec, pub))
            self.get_logger().info(
                f'{spec.topic}/points -> {spec.range_topic}  frame={spec.frame_id} '
                f'grid={spec.h_samples}x{spec.v_samples} fov={math.degrees(2 * spec.half_fov):.0f}° '
                f'range=[{spec.min_range}, {spec.max_range}] m  mount_z={spec.mount_z:.3f} m')

    @staticmethod
    def _xyz(cloud: PointCloud2) -> np.ndarray:
        """Extract float32 x, y, z of every point (any point_step / field order)."""
        offsets = {f.name: f.offset for f in cloud.fields}
        n = cloud.width * cloud.height
        if n == 0 or not all(k in offsets for k in 'xyz'):
            return np.empty((0, 3))
        raw = np.frombuffer(bytes(cloud.data), dtype=np.uint8).reshape(n, cloud.point_step)
        dtype = np.dtype('>f4' if cloud.is_bigendian else '<f4')
        cols = [raw[:, offsets[k]:offsets[k] + 4].copy().view(dtype).ravel() for k in 'xyz']
        return np.stack(cols, axis=1).astype(float)

    def _on_cloud(self, cloud: PointCloud2, model: RangeModel, pub):
        spec = model.spec
        msg = Range()
        msg.header.stamp = cloud.header.stamp
        msg.header.frame_id = cloud.header.frame_id or spec.frame_id
        msg.radiation_type = RADIATION[SENSOR_FAMILIES[spec.kind]['radiation']]
        msg.field_of_view = 2.0 * spec.half_fov
        msg.min_range = spec.min_range
        msg.max_range = spec.max_range
        msg.range = model.measure_points(self._xyz(cloud))
        pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RangeSensorsNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
