"""Bridge HTTP port resolution shared by bridge_node and evaluation_markers."""
import os
import unittest
from unittest import mock

from combini_brain.bridge_config import DEFAULT_PORT, PORT_ENV, bridge_port, bridge_url


class BridgePortTests(unittest.TestCase):
    def test_default_is_the_historical_port(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(PORT_ENV, None)
            self.assertEqual(bridge_port(), 5000)
            self.assertEqual(bridge_port(0), DEFAULT_PORT)   # ROS param default 0 = unset
            self.assertEqual(bridge_url("/command"), "http://127.0.0.1:5000/command")

    def test_env_then_explicit_value_win(self):
        with mock.patch.dict(os.environ, {PORT_ENV: "5141"}):
            self.assertEqual(bridge_port(), 5141)
            self.assertEqual(bridge_port(0), 5141)
            self.assertEqual(bridge_port(5200), 5200)

    def test_invalid_ports_are_rejected(self):
        for value in (-1, 70000, "abc"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bridge_port(value)


if __name__ == "__main__":
    unittest.main()
