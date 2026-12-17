"""Exercise the real bridge control loop with synthetic scans; no ROS publication."""
import math
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from combini_brain import bridge_node as b


class ObstacleTests(unittest.TestCase):
    def drive(self, scene):
        node = b.BridgeNode.__new__(b.BridgeNode)
        node._scan_lock = threading.Lock()
        node._clear_since = node._scan_received_at = None
        node.count_publishers = lambda topic: 1
        clock = SimpleNamespace(t=0.)
        commands = []
        def scan(distance):
            node._scan_cb(SimpleNamespace(ranges=[distance], angle_min=0.,
                                          angle_increment=.1, range_max=8.))
        def tick(dt):
            clock.t += dt
            node._pose_received_at = clock.t
            scene(clock.t, scan)
        def publish(cmd):
            commands.append((clock.t, cmd.linear.x, cmd.angular.z))
            b._pose['x'] += cmd.linear.x * .1
        node.cmd_pub = Mock(publish=publish)
        with (patch.object(b, '_pose', dict(x=0., y=0., yaw=0.)),
              patch.object(b, '_nav_cancel', threading.Event()),
              patch.object(b, '_nav_status', {}),
              patch.object(b.time, 'monotonic', lambda: clock.t),
              patch.object(b.time, 'sleep', tick)):
            tick(0)
            result = node._drive_to(.8, 0.)
        return result, commands

    def test_crossing_then_clear(self):
        def scene(t, scan):
            scan(math.inf if t < .5 or t >= 3 else (.7 if t > 1 else .4))
        outcome, cmds = self.drive(scene)
        self.assertEqual(outcome[0], 'arrived')
        self.assertTrue(any(v > 0 for t,v,w in cmds if t < .5))
        self.assertFalse(any(v or w for t,v,w in cmds if .5 <= t < 4))
        self.assertTrue(any(v > 0 for t,v,w in cmds if t >= 4))

    def test_persistent(self):
        outcome, cmds = self.drive(lambda t, scan: scan(.4))
        self.assertEqual(outcome, ('blocked', 'front_lidar'))
        self.assertFalse(any(v or w for t,v,w in cmds))

    def test_scan_dropout(self):
        outcome, cmds = self.drive(lambda t, scan: scan(.4 if t < .1 else math.inf) if t < .5 else None)
        self.assertEqual(outcome, ('blocked', 'pose_or_scan_unavailable'))
        self.assertFalse(any(v or w for t,v,w in cmds))

    def test_cancel_wait(self):
        def scene(t, scan):
            scan(.4)
            if t > 1:
                b._nav_cancel.set()
        outcome, cmds = self.drive(scene)
        self.assertEqual(outcome[0], 'cancelled')
        self.assertFalse(any(v or w for t,v,w in cmds))
