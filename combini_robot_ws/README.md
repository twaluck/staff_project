# Combini-Staff Robot — ROS 2 Workspace

A sample wheeled-humanoid convenience-store ("combini") staff robot.
Heavy AI runs on your PC; the robot (Raspberry Pi) handles sensors + motors.
This workspace lets you **simulate the whole robot in Gazebo first**, then port
the same code to real hardware.

## Package layout

| Package | Type | Purpose | Status |
|---------|------|---------|--------|
| `combini_description` | ament_cmake | URDF/Xacro robot, sensor suite (camera, IMU, 4x ToF, 4x ultrasonic, sim-only LiDAR), diff/mecanum drive, perception ground truth | **working** |
| `combini_simulation`  | ament_cmake | layout YAMLs, procedural store generator, 3 store worlds, 11 scenario worlds, Gazebo launch | **working** |
| `combini_brain`       | ament_python | guidance controller `bridge_node` (HTTP), lane-graph routes, layout loader, rule-based `brain_node` | **working** |
| `combini_evaluation`  | ament_python | simulated customers, scenario runner, ground-truth metrics, batch benchmark, analysis | **working** |
| `combini_control`     | ament_python | gestures within joint limits, range-sensor model/republisher, keyboard teleop | **working** (sim) |
| `combini_navigation`  | ament_cmake | Nav2 + slam_toolbox config, SLAM map and ground-truth maps | config only |
| `combini_audio`       | ament_python | Vosk STT, espeak TTS | basic |
| `combini_perception`  | ament_python | Camera -> YOLO object detection | placeholder |
| `combini_bringup`     | ament_cmake | Top-level launch files | placeholder |

**Research benchmark:** see [docs/SIMULATION_ENVIRONMENT.md](docs/SIMULATION_ENVIRONMENT.md)
for the environment, scenarios, metrics, how to reproduce results and the
modelling assumptions to state in a paper.

```bash
source /opt/ros/jazzy/setup.bash && export PATH=/usr/bin:$PATH   # bypass the workspace venv
colcon build --symlink-install && source install/setup.bash
ros2 launch combini_evaluation scenario.launch.py scenario:=s03_crossing_customer headless:=false
ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4
ros2 run combini_evaluation analyze_results
```

## Robot model (combini_description)

- BASE: 4-wheel base (simulated as skid-steer diff drive by default, `drive:=mecanum`
  optional), IMU, 4x ToF + 4x ultrasonic range sensors, SIM-ONLY 360° LiDAR
- TORSO: chest display, speaker; two 4-DOF arms
- HEAD: 2-DOF neck, Pi camera (with ROS optical frame), face display, microphone
- Validated: expands to **45 links, 44 joints (14 movable)**; details, sensor noise
  models and measured drive behaviour in `src/combini_description/README.md`.

## Prerequisites (on your PC, Ubuntu 24.04)

- ROS 2 Jazzy (or Humble — adjust Gazebo plugin names if Humble)
- Gazebo (Harmonic) + `ros_gz_sim`, `ros_gz_bridge`
- `xacro`, `robot_state_publisher`, `joint_state_publisher_gui`, `rviz2`
- `nav2_bringup` (for the navigation phase)

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz \
  ros-jazzy-joint-state-publisher-gui ros-jazzy-xacro ros-jazzy-nav2-bringup
```

## Build

```bash
cd combini_robot_ws
colcon build --symlink-install
source install/setup.bash
```

## Run

### 1. View the robot model in RViz (no physics)
```bash
ros2 launch combini_description view_robot.launch.py
```
You should see the robot; use the joint sliders to spin the wheels.

### 2. Simulate in Gazebo
```bash
ros2 launch combini_simulation gazebo.launch.py
```
Gazebo opens with the generated store (shelves stocked with products) and the robot spawned.
Options: `layout:=combini_compact|combini_wide_l`, `sim_lidar:=false`, `drive:=mecanum`,
`perception_gt:=true`, `headless:=true` (see `combini_description/README.md`).

### 3. Drive it
```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```
Drive with the keyboard — confirms the diff-drive + /cmd_vel bridge works.

### 4. Test the brain (fake commands)
```bash
ros2 run combini_brain brain_node
# in another terminal:
ros2 topic pub --once /speech_text std_msgs/String "{data: 'go forward'}"
ros2 topic pub --once /speech_text std_msgs/String "{data: 'hello'}"
ros2 topic pub --once /speech_text std_msgs/String "{data: 'stop'}"
```
Watch the brain log its decisions, publish /cmd_vel, and publish /tts_text.

## Topic map (the data flow)

```
/image_raw  -> [perception] -> /detections ┐
/speech_text -> ............................ ├-> [brain] -> /cmd_vel  -> base
/barcode    -> ............................ ┘            -> /tts_text -> speaker
/scan, /odom, /imu -> [navigation / Nav2]
```

## Next steps (in order)

1. Build + view in RViz (verify the model). 
2. Spawn + drive in Gazebo.
3. Fill in `combini_perception` (YOLO on /image_raw).
4. Fill in `combini_audio` (Whisper STT -> /speech_text, TTS from /tts_text).
5. Upgrade `combini_brain._parse_intent()` to call a local LLM (Ollama) on the PC.
6. Add Nav2 in `combini_navigation` for "go to shelf 3".
7. Port to hardware: implement `combini_control` to drive the real Pi motors;
   swap the simulated camera/mic for the real devices. Brain/perception/nav code
   stays the same.
```
