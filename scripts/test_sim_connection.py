#!/usr/bin/env python3
"""Quick connectivity test for the VM robot simulator.

Run:
    python scripts/test_sim_connection.py
    python scripts/test_sim_connection.py --url http://192.168.1.42:5000
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conbini_robot.robot_control import SimRobotClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="Simulator URL, e.g. http://192.168.1.42:5000")
    args = ap.parse_args()

    robot = SimRobotClient(base_url=args.url)
    print(f"Connecting to {robot.base_url} ...")

    if not robot.is_alive():
        print("FAILED: simulator not reachable.")
        print("Check: VM is running, sim server started, IP correct,")
        print("and VM network is bridged (or port 5000 forwarded).")
        sys.exit(1)

    print("Connected. Pose:", robot.pose())

    print("Running demo sequence...")
    robot.do("move_forward", "Coming right over!")
    robot.do("turn_left", "Looking to my left.")
    robot.do("stop", "Here you go.")
    robot.say("We close at 11 PM.")
    print("Done. Final pose:", robot.pose())


if __name__ == "__main__":
    main()
