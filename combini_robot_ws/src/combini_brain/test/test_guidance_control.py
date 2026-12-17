"""Exercise the Gazebo controller with ROS messages and controlled sensor input."""
import math
import unittest
from threading import Lock
from unittest.mock import Mock, patch

from sensor_msgs.msg import LaserScan
from combini_brain import bridge_node as bridge


class GuidanceControlTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.node.block_timeout = bridge.STOP_GIVE_UP_S   # navigation_mode 'stop'
        self.node._planner = None
        self.node._sensors_ready.return_value = True
        self.node._obstacle_ahead.return_value = False
        self.node._scan_lock = Lock()
        self.node._scan_received_at = self.node._clear_since = None
        bridge._nav_cancel.clear()
        self.addCleanup(bridge._nav_cancel.clear)

    def test_invalid_forward_scan_expires_immediately(self):
        for ranges, expected in (([math.inf], math.inf), ([-math.inf], 0.0),
                                 ([0.4], 0.4), ([math.nan], None), ([], None)):
            scan = LaserScan(angle_min=0.0, angle_increment=0.01, range_max=20.0, ranges=ranges)
            bridge.BridgeNode._scan_cb(self.node, scan)
            if expected is None:
                self.assertIsNone(self.node._front_range)
            else:
                self.assertAlmostEqual(self.node._front_range, expected)
            self.assertEqual(self.node._scan_received_at is None, expected is None)

    def test_position_without_heading_does_not_report_arrival(self):
        # Turning displaces the base back outside the 10 cm alignment entry
        # threshold. It must finish turning while inside the 18 cm goal circle.
        poses = [(0.13, 0.0), (0.14, math.pi / 2)]
        with patch.dict(bridge._pose, x=0.08, y=0.0, yaw=0.0):
            def advance(_):
                x, yaw = poses.pop(0)
                bridge._pose.update(x=x, yaw=yaw)
            with patch.object(bridge.time, "sleep", side_effect=advance):
                result = bridge.BridgeNode._drive_to(self.node, 0, 0, math.pi / 2)
        self.assertEqual(result, ("arrived", "goal_pose_reached"))
        for call in self.node.cmd_pub.publish.call_args_list:
            self.assertEqual(call.args[0].linear.x, 0)
            self.assertGreater(call.args[0].angular.z, 0)

    def test_blocked_waypoint_ends_the_route_and_stops(self):
        self.node._drive_to.return_value = ("blocked", "front_lidar")
        with patch.dict(bridge._nav_status, state="idle"), patch.dict(bridge._pose, x=7.2, y=-4.5):
            bridge.BridgeNode.navigate_to(self.node, "noodle_shelf", "test-id", "arrived")
            bridge._nav_thread.join(2)
            status = bridge._nav_snapshot()
        self.node._drive_to.assert_called_once_with(7.2, 0.0, None)
        self.assertEqual((status["state"], status["waypoint"]), ("blocked", 1))
        self.assertGreater(status["waypoint_count"], 1)
        self.node.tts_pub.publish.assert_not_called()
        stop = self.node.cmd_pub.publish.call_args.args[0]
        self.assertEqual((stop.linear.x, stop.angular.z), (0, 0))

    def test_missing_sensors_or_obstacle_prevents_forward_motion(self):
        with patch.dict(bridge._pose, x=0.0, y=0.0, yaw=0.0):
            for ready, obstacle, reason in ((False, False, "pose_or_scan_unavailable"),
                                            (True, True, "front_lidar")):
                self.node._sensors_ready.return_value = ready
                self.node._obstacle_ahead.return_value = obstacle
                with (patch.object(bridge.time, "monotonic", side_effect=range(120)),
                      patch.object(bridge.time, "sleep")):
                    self.assertEqual(bridge.BridgeNode._drive_to(self.node, 1, 0),
                                     ("blocked", reason))
        for call in self.node.cmd_pub.publish.call_args_list:
            self.assertEqual((call.args[0].linear.x, call.args[0].angular.z), (0, 0))
