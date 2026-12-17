#!/usr/bin/env python3
"""
combini_control.keyboard_teleop  (4-DOF arms)
=============================================
Drive the robot AND trigger arm gestures from the keyboard.

DRIVING:
  w = forward    s = back
  a = turn left  d = turn right
  x = stop

GESTURES:
  q = wave left      e = wave right
  z = point left     c = point right
  r = raise both     f = lower both

  SPACE = stop motion + lower arms
  CTRL-C = quit

Publishes:
  /cmd_vel     (geometry_msgs/Twist)
  /arm_command (std_msgs/String)
"""
import sys
import termios
import tty
import select
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String

HELP = """
=== COMBINI ROBOT KEYBOARD CONTROL ===
 DRIVE:  w/s = fwd/back   a/d = turn L/R   x = stop
 ARMS :  q/e = wave L/R   z/c = point L/R   r = raise both   f = lower both
 SPACE: stop + lower arms     CTRL-C: quit
"""

LIN = 0.2
ANG = 0.5


class KeyboardTeleop(Node):
    def __init__(self):
        super().__init__('keyboard_teleop')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(String, '/arm_command', 10)
        self.get_logger().info('Keyboard teleop started.')
        print(HELP)

    def run(self):
        old = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            while rclpy.ok():
                key = self._get_key()
                if key == '\x03':
                    break
                self._handle(key)
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
            self.cmd_pub.publish(Twist())

    def _get_key(self):
        r, _, _ = select.select([sys.stdin], [], [], 0.1)
        if r:
            return sys.stdin.read(1)
        return ''

    def _handle(self, key):
        twist = Twist()
        if key == 'w':
            twist.linear.x = LIN
            self.cmd_pub.publish(twist)
        elif key == 's':
            twist.linear.x = -LIN
            self.cmd_pub.publish(twist)
        elif key == 'a':
            twist.angular.z = ANG
            self.cmd_pub.publish(twist)
        elif key == 'd':
            twist.angular.z = -ANG
            self.cmd_pub.publish(twist)
        elif key == 'x':
            self.cmd_pub.publish(Twist())
        elif key == 'q':
            self._arm('wave_left')
        elif key == 'e':
            self._arm('wave_right')
        elif key == 'z':
            self._arm('point_left')
        elif key == 'c':
            self._arm('point_right')
        elif key == 'r':
            self._arm('raise_both')
        elif key == 'f':
            self._arm('lower_both')
        elif key == ' ':
            self.cmd_pub.publish(Twist())
            self._arm('lower_both')

    def _arm(self, cmd):
        self.arm_pub.publish(String(data=cmd))
        self.get_logger().info(f'Gesture: {cmd}')


def main(args=None):
    rclpy.init(args=args)
    node = KeyboardTeleop()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
