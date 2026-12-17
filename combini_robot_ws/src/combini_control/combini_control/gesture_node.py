#!/usr/bin/env python3
"""combini_control.gesture_node — arm gestures + neck behaviours.

Topics
  /arm_command  (std_msgs/String, in)  gesture name, see gesture_engine.GESTURES:
                wave, wave_left, wave_right, point_left, point_right,
                raise_both, lower_both, bow, greet, call_staff
  /neck_command (std_msgs/String, in)  center | look_left | look_right | look_up |
                look_down | nod | shake | pan_tilt <pan> <tilt> |
                look_at <x> <y> <z> (base_footprint, m) | idle on | idle off
  /joint_cmd/<joint> (std_msgs/Float64, out) targets for the gz
                JointPositionController of all 10 neck + arm joints; sent at
                ``rate`` while moving, otherwise re-sent once per second (the
                controllers hold the last target, so idle streaming is wasted CPU)
  /joint_states (sensor_msgs/JointState, out) only if publish_joint_states:=true
                (RViz-only use with view_robot_gestures.launch.py, no simulator)

Parameters
  robot_description (string)  URDF; joint limits and head height are parsed
                              from it (falls back to the built-in table)
  rate (double, 30.0)         command rate, Hz
  idle_neck (bool, false)     start with the idle neck-scanning behaviour on
  publish_joint_states (bool, false)
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String

from combini_control.gesture_engine import JOINTS, GESTURES, GestureEngine
from combini_control.urdf_utils import Kinematics, parse_joint_limits


class GestureNode(Node):
    def __init__(self):
        super().__init__('gesture_node')
        self.declare_parameter('robot_description', '')
        self.declare_parameter('rate', 30.0)
        self.declare_parameter('idle_neck', False)
        self.declare_parameter('publish_joint_states', False)

        limits, head_height = None, 1.12
        urdf = self.get_parameter('robot_description').value
        if urdf:
            try:
                limits = parse_joint_limits(urdf)
                head_height = float(Kinematics(urdf).link_pose('head_link')[0][2])
                missing = [j for j in JOINTS if j not in limits]
                if missing:
                    self.get_logger().warn(f'URDF lacks limits for {missing}; using defaults')
            except Exception as exc:  # malformed URDF: keep the built-in table
                self.get_logger().error(f'Could not parse robot_description: {exc}')
                limits = None
        source = 'robot_description' if limits else 'built-in table'
        self.engine = GestureEngine(limits, head_height=head_height,
                                    log=lambda m: self.get_logger().warn(m))
        self.engine.idle_enabled = bool(self.get_parameter('idle_neck').value)

        self.create_subscription(String, '/arm_command', self.on_arm, 10)
        self.create_subscription(String, '/neck_command', self.on_neck, 10)
        self.pubs = {j: self.create_publisher(Float64, f'/joint_cmd/{j}', 10) for j in JOINTS}
        self.js_pub = None
        if self.get_parameter('publish_joint_states').value:
            self.js_pub = self.create_publisher(JointState, '/joint_states', 10)
        rate = float(self.get_parameter('rate').value)
        self.dt = 1.0 / rate
        self._last_sent = None
        self._ticks_since_send = 0
        self._keepalive_ticks = max(1, int(round(rate)))
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(
            f'Gesture node ready on /arm_command, /neck_command (limits from {source}, '
            f'head height {head_height:.3f} m, gestures: {", ".join(sorted(GESTURES))})')

    def on_arm(self, msg: String):
        cmd = msg.data.strip()
        if self.engine.start(cmd):
            self.get_logger().info(f'Gesture: {cmd}')
        else:
            self.get_logger().warn(f'Unknown gesture: {cmd!r} (known: {sorted(GESTURES)})')

    def on_neck(self, msg: String):
        if self.engine.neck_command(msg.data):
            self.get_logger().info(f'Neck: {msg.data.strip()}')
        else:
            self.get_logger().warn(f'Unknown neck command: {msg.data!r}')

    def _tick(self):
        pose = self.engine.step(self.dt)
        self._ticks_since_send += 1
        if pose != self._last_sent or self._ticks_since_send >= self._keepalive_ticks:
            for j in JOINTS:
                self.pubs[j].publish(Float64(data=float(pose[j])))
            self._last_sent = pose
            self._ticks_since_send = 0
        if self.js_pub is not None:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = list(JOINTS)
            js.position = [float(pose[j]) for j in JOINTS]
            self.js_pub.publish(js)


def main(args=None):
    rclpy.init(args=args)
    node = GestureNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
