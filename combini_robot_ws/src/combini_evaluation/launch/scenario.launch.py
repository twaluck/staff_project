"""Run one benchmark scenario end to end (simulator + controller + customers + scorer).

  ros2 launch combini_evaluation scenario.launch.py scenario:=s03_crossing_customer
      [seed:=-1] [run_id:=] [results_dir:=./results] [headless:=true]
      [bridge_port:=5100] [start_runner:=true] [controller:=replan|stop]
      [chime:=auto|true|false]   (auto: on with replan, off with stop)

Interactive: customers walk while you drive the robot yourself
  ros2 launch combini_evaluation scenario.launch.py scenario:=demo_busy_store \
      headless:=false start_runner:=false
  curl -X POST localhost:5100/command -d '{"action":"navigate","destination":"drink_fridge","request_id":"1"}'

Starts combini_simulation/gazebo.launch.py with the scenario's pre-generated
world (worlds/scenarios/<scenario>.world), its layout and sensor config
(no_lidar -> sim_lidar:=false), bridge_node (the guidance controller under
test) on `bridge_port`, pedestrian_sim (if the scenario has customers) and
scenario_runner. The launch shuts down when the runner exits; results are in
<results_dir>/<scenario>/<run_id>/. With start_runner:=false the scene stays
up for interactive use: nothing is scored and the customers start walking
as soon as the simulation runs (pedestrian_sim autostart).
"""
import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

from combini_evaluation.scenario import load_scenario, scenario_world


def _setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context).strip()  # noqa: E731
    scenario = load_scenario(get("scenario"))
    world, _ = scenario_world(scenario["name"])
    port = get("bridge_port") or os.environ.get("COMBINI_BRIDGE_PORT") or "5100"
    headless = get("headless")
    env = {"COMBINI_LAYOUT": scenario["layout"], "COMBINI_BRIDGE_PORT": port}
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("combini_simulation"), "launch", "gazebo.launch.py")),
        launch_arguments={
            "world": str(world), "layout": scenario["layout"], "headless": headless,
            "sim_lidar": "false" if scenario["sensor_config"] == "no_lidar" else "true",
            "bridge_port": port,
            "start_markers": "false" if headless == "true" else "true",
        }.items())
    mode = get("controller")
    chime = get("chime")
    default_chime = "true" if mode == "replan" else "false"
    label = f"bridge_{mode}" if chime in ("auto", default_chime) else \
        f"bridge_{mode}_{'chime' if chime == 'true' else 'quiet'}"
    actions = [sim, Node(package="combini_brain", executable="bridge_node", name="bridge_node",
                         output="screen", additional_env=env,
                         parameters=[{"http_port": int(port), "navigation_mode": mode,
                                      "chime": chime}])]
    common = {"scenario": scenario["name"], "seed": int(get("seed")), "use_sim_time": True}
    if scenario["pedestrians"]:
        actions.append(Node(package="combini_evaluation", executable="pedestrian_sim",
                            name="pedestrian_sim", output="screen", additional_env=env,
                            parameters=[{**common, "autostart": get("start_runner") != "true"}]))
    if get("start_runner") == "true":
        runner = Node(package="combini_evaluation", executable="scenario_runner",
                      name="scenario_runner", output="screen", additional_env=env,
                      parameters=[{**common, "run_id": get("run_id"), "controller": label,
                                   "results_dir": get("results_dir") or os.path.join(os.getcwd(), "results"),
                                   "bridge_port": int(port)}])
        actions += [runner, RegisterEventHandler(OnProcessExit(
            target_action=runner, on_exit=[EmitEvent(event=Shutdown(reason="scenario finished"))]))]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", description="scenario name (config/scenarios/<name>.yaml)"),
        DeclareLaunchArgument("seed", default_value="-1", description="-1 = scenario default seed"),
        DeclareLaunchArgument("run_id", default_value="", description="empty = timestamp"),
        DeclareLaunchArgument("results_dir", default_value="", description="empty = ./results"),
        DeclareLaunchArgument("headless", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("bridge_port", default_value="",
                              description="bridge HTTP port (empty = $COMBINI_BRIDGE_PORT or 5100)"),
        DeclareLaunchArgument("start_runner", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("controller", default_value="replan", choices=["replan", "stop"],
                              description="bridge_node navigation_mode: replan (detour/other aisle) "
                                          "or stop (original stop-and-wait baseline)"),
        DeclareLaunchArgument("chime", default_value="auto", choices=["auto", "true", "false"],
                              description="attention chime; auto = on with replan, off with stop"),
        OpaqueFunction(function=_setup),
    ])
