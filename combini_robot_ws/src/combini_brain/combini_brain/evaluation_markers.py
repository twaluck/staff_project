#!/usr/bin/env python3
"""Show observed navigation state in the Gazebo GUI.

Goal disc, route trail, final state, and a yellow flash above the robot's
head for each attention chime (/robot/chime), so the chime also shows in
silent screen recordings."""
import json
import math
import time
import urllib.request

import rclpy
from rclpy.node import Node as RosNode
from gz.transport13 import Node as GazeboNode
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.pose_v_pb2 import Pose_V
from std_msgs.msg import String

from combini_brain.bridge_config import bridge_url
from combini_brain.store_layout import odom_to_world
from combini_brain.store_routes import DESTINATIONS as ROUTE_DESTINATIONS, SPAWN

# Bridge destinations use entrance-relative odometry; labels and positions
# come from the active store layout (see combini_brain.store_layout).
DESTINATIONS = {
    key: (goal["name_en"].upper(), goal["x"], goal["y"])
    for key, goal in ROUTE_DESTINATIONS.items()
}
COLORS = {
    "accepted": (1.0, 0.65, 0.05), "moving": (1.0, 0.65, 0.05),
    "arrived": (0.05, 0.9, 0.25), "blocked": (1.0, 0.1, 0.1),
    "timeout": (1.0, 0.1, 0.1), "cancelled": (0.75, 0.35, 0.9),
    "cancelling": (0.75, 0.35, 0.9),
}
STATES = {
    "accepted": "REQUEST ACCEPTED", "moving": "MOVING",
    "arrived": "ARRIVED", "blocked": "BLOCKED",
    "timeout": "TIMEOUT", "cancelled": "CANCELLED", "cancelling": "CANCELLING",
}


def world(x, y):
    """Odom (entrance-relative) position -> Gazebo world position."""
    wx, wy, _ = odom_to_world(x, y, 0.0, SPAWN)
    return (wx, wy)


class EvaluationMarkers(RosNode):
    def __init__(self):
        super().__init__("navigation_evaluation_markers")
        self.gz = GazeboNode()
        self.gz.subscribe(Pose_V, "/world/combini_store/dynamic_pose/info", self.on_gazebo_pose)
        # Same port resolution as bridge_node: 'http_port' param > $COMBINI_BRIDGE_PORT > 5000.
        self.status_url = bridge_url("/", self.declare_parameter("http_port", 0).value)
        self.create_timer(1.0, self.update)
        self.create_subscription(String, "/robot/chime", self.on_chime, 10)
        self.pose = None
        self.pose_time = 0.0
        self.request_id = None
        self.path = []
        self.last_status = None
        self.get_logger().info(f"Gazebo navigation evaluation markers started ({self.status_url})")

    def on_gazebo_pose(self, msg):
        for pose in msg.pose:
            if pose.name == "combini_robot":
                self.pose = (pose.position.x, pose.position.y)
                self.pose_time = time.monotonic()
                break

    def on_chime(self, _msg):
        if self.pose is None or time.monotonic() - self.pose_time > 3.0:
            return
        m = self.marker(6, Marker.SPHERE, (*self.pose, 1.85), (0.28, 0.28, 0.28), (1.0, 0.9, 0.1))
        m.lifetime.sec, m.lifetime.nsec = 1, 200_000_000
        self.send(m)

    def send(self, marker):
        try:
            self.gz.request("/marker", marker, Marker, Empty, 50)
        except Exception as error:
            self.get_logger().warning(f"Gazebo marker error: {error}")

    def marker(self, marker_id, kind, position, scale, color, text=""):
        m = Marker()
        m.ns = "navigation_evaluation"
        m.id = marker_id
        m.action = Marker.ADD_MODIFY
        m.type = kind
        m.pose.position.x, m.pose.position.y, m.pose.position.z = position
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.material.diffuse.r, m.material.diffuse.g, m.material.diffuse.b = color
        m.material.diffuse.a = 1.0
        m.material.ambient.CopyFrom(m.material.diffuse)
        m.material.emissive.CopyFrom(m.material.diffuse)
        m.text = text
        return m

    def clear(self):
        for marker_id in (1, 2, 3, 4, 5):
            m = Marker(ns="navigation_evaluation", id=marker_id, action=Marker.DELETE_MARKER)
            self.send(m)

    def update(self):
        try:
            with urllib.request.urlopen(self.status_url, timeout=0.5) as response:
                data = json.load(response)
            nav = data["navigation"]
        except Exception:
            if self.last_status != "offline":
                self.clear()
                self.get_logger().warning("Bridge unavailable; evaluation display cleared")
                self.last_status = "offline"
            return

        request_id = nav.get("request_id")
        destination = DESTINATIONS.get(nav.get("destination"))
        state = nav.get("state")
        if not request_id or destination is None or state not in STATES:
            if self.request_id:
                self.clear()
                self.request_id = None
            return
        if request_id != self.request_id:
            self.clear()
            self.path = []
            self.request_id = request_id
        gx, gy = world(destination[1], destination[2])
        color = COLORS[state]
        pose_available = self.pose is not None and time.monotonic() - self.pose_time < 3.0
        if state == "arrived":
            if not pose_available:
                color = (1.0, 0.65, 0.05)
            elif math.dist(self.pose, (gx, gy)) > 0.45:
                color = (1.0, 0.1, 0.1)
        self.send(self.marker(1, Marker.CYLINDER, (gx, gy, 0.08), (0.75, 0.75, 0.15), color))
        self.send(self.marker(2, Marker.TEXT, (gx, gy, 2.7), (0.55, 0.55, 0.55), color,
                              "GOAL: " + destination[0]))
        self.send(self.marker(3, Marker.TEXT, (gx, gy, 2.05), (0.55, 0.55, 0.55), color,
                              STATES[state]))
        if pose_available and state in ("accepted", "moving"):
            x, y = self.pose
            if not self.path or math.dist(self.path[-1], (x, y)) > 0.12:
                self.path.append((x, y))
                self.path = self.path[-400:]
        if len(self.path) > 1:
            line = self.marker(4, Marker.LINE_STRIP, (0, 0, 0), (1, 1, 1), (0.1, 0.7, 1))
            for x, y in self.path:
                p = line.point.add()
                p.x, p.y, p.z = x, y, 0.12
            self.send(line)
        if pose_available and state in ("arrived", "blocked", "timeout", "cancelled"):
            x, y = self.pose
            self.send(self.marker(5, Marker.CYLINDER, (x, y, 0.12), (0.45, 0.45, 0.18), color))
        self.last_status = state


def main():
    rclpy.init()
    node = EvaluationMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.clear()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
