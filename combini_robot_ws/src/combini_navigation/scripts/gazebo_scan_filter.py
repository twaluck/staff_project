#!/usr/bin/env python3
"""Mask simulated LiDAR returns inside the robot footprint."""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class GazeboScanFilter(Node):
    def __init__(self):
        super().__init__("gazebo_scan_filter")
        self.publisher = self.create_publisher(LaserScan, "/scan_navigation", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.filter_scan, qos_profile_sensor_data)

    def filter_scan(self, scan):
        for index, distance in enumerate(scan.ranges):
            if not math.isfinite(distance):
                continue
            angle = scan.angle_min + index * scan.angle_increment
            # LiDAR is 0.12 m forward of base_footprint. Mask the robot body
            # and its trim in this simulation model; leave other returns intact.
            x = 0.12 + distance * math.cos(angle)
            y = distance * math.sin(angle)
            if -0.27 <= x <= 0.30 and abs(y) <= 0.25:
                scan.ranges[index] = math.nan
        self.publisher.publish(scan)


def main():
    rclpy.init()
    node = GazeboScanFilter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
