"""HTTP client for the robot-body simulator running in the Ubuntu VM.

The simulator exposes a tiny REST API on port 5000:
    POST /command  {"action": "...", "say": "..."}  -> {"ok": true, "pose": {...}}
    GET  /         -> {"pose": {...}, ...}

Configure the VM address (pick one, highest priority first):
    1. SimRobotClient(base_url="http://192.168.x.x:5000")
    2. env var ROBOT_SIM_URL=http://192.168.x.x:5000
    3. deployment/configs/robot_config.yaml -> simulator.url

Usage:
    from conbini_robot.robot_control import SimRobotClient

    robot = SimRobotClient()
    robot.do("move_forward", "Coming right over!")
    robot.say("We close at 11 PM.")
    print(robot.pose())
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests

DEFAULT_URL = "http://192.168.x.x:5000"  # replace x.x with your VM's IP
VALID_ACTIONS = {"move_forward", "move_backward", "turn_left", "turn_right", "stop", "none"}


def _url_from_config() -> Optional[str]:
    """Read simulator.url from robot_config.yaml if available."""
    try:
        import yaml
        cfg_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..",
            "deployment", "configs", "robot_config.yaml",
        )
        with open(os.path.normpath(cfg_path)) as f:
            cfg = yaml.safe_load(f) or {}
        return (cfg.get("simulator") or {}).get("url")
    except Exception:
        return None


class SimRobotClient:
    """Thin wrapper around the VM simulator's REST API.

    Drop-in 'robot body' for dev: dialog/perception code calls the same
    methods it would on real hardware, and the sim moves instead.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = 5.0):
        self.base_url = (
            base_url
            or os.environ.get("ROBOT_SIM_URL")
            or _url_from_config()
            or DEFAULT_URL
        ).rstrip("/")
        self.timeout = timeout

    # ── core API ──────────────────────────────────────────────────────────
    def do(self, action: str = "none", say: str = "") -> Dict[str, Any]:
        """Send a command to the robot body. Returns {"ok": ..., "pose": ...}."""
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unknown action {action!r}. Valid: {sorted(VALID_ACTIONS)}")
        r = requests.post(
            f"{self.base_url}/command",
            json={"action": action, "say": say},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def status(self) -> Dict[str, Any]:
        """Read full robot status back from the sim."""
        r = requests.get(self.base_url, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    # ── convenience helpers ──────────────────────────────────────────────
    def say(self, text: str) -> Dict[str, Any]:
        """Speak without moving."""
        return self.do("none", text)

    def move_forward(self, say: str = "") -> Dict[str, Any]:
        return self.do("move_forward", say)

    def turn_left(self, say: str = "") -> Dict[str, Any]:
        return self.do("turn_left", say)

    def turn_right(self, say: str = "") -> Dict[str, Any]:
        return self.do("turn_right", say)

    def stop(self, say: str = "") -> Dict[str, Any]:
        return self.do("stop", say)

    def pose(self) -> Dict[str, Any]:
        """Current {"x": .., "y": ..} pose."""
        return self.status().get("pose", {})

    def is_alive(self) -> bool:
        """True if the sim responds."""
        try:
            self.status()
            return True
        except requests.RequestException:
            return False
