# combini_control

Arm / neck gestures, the simulated range-sensor republisher and keyboard teleop.
All motion and sensor models live in ROS-free modules so they are unit-tested
without a simulator:

| module | role |
|---|---|
| `combini_control/gesture_engine.py` | keyframe gesture player: URDF joint-limit clamping, velocity limiting, neck commands, idle hook |
| `combini_control/gesture_node.py` | ROS wrapper (`/arm_command`, `/neck_command` → `/joint_cmd/<joint>`) |
| `combini_control/range_model.py` | gpu_lidar ray grid → one REP-117 range (cone mask, floor rejection, datasheet noise) |
| `combini_control/range_sensors_node.py` | ROS wrapper (`/{tof,ultrasonic}/<side>/points` → `/range/<kind>_<side>`) |
| `combini_control/urdf_utils.py` | joint limits + forward kinematics from a URDF string |

Run the tests (no simulator, but a sourced workspace so `xacro` can expand the robot):

```bash
source /opt/ros/jazzy/setup.bash && export PATH=/usr/bin:$PATH
source install/setup.bash
cd src/combini_control && /usr/bin/python3 -m pytest -q
```

## gesture_node

Started by `combini_simulation/launch/gazebo.launch.py` (`start_gesture:=true`, default)
with the expanded URDF as `robot_description`, from which it reads every joint limit
(falls back to `DEFAULT_LIMITS`, which a test checks against the URDF).

| topic | type | |
|---|---|---|
| `/arm_command` | `std_msgs/String` in | gesture name (below) |
| `/neck_command` | `std_msgs/String` in | neck command (below) |
| `/joint_cmd/<joint>` | `std_msgs/Float64` out | position targets for the 10 gz JointPositionControllers; streamed at `rate` while moving, 1 Hz keep-alive otherwise |
| `/joint_states` | `sensor_msgs/JointState` out | only with `publish_joint_states:=true` (RViz-only, `combini_description/launch/view_robot_gestures.launch.py`) |

Parameters: `robot_description` (string), `rate` (30 Hz), `idle_neck` (false),
`publish_joint_states` (false).

Gestures (every action `combini_brain/bridge_node.py` accepts; a test parses
`GESTURE_ACTIONS` from the bridge and fails if one is missing):

| name | motion | ends |
|---|---|---|
| `wave_right`, `wave_left`, `wave` (= right) | abduct, raise forearm vertical, 3 forearm swings in the frontal plane | rest |
| `point_left`, `point_right` | arm out sideways and slightly forward, head turns the same way, 2.5 s hold | rest |
| `raise_both` | both forearms up | **holds** until `lower_both` |
| `lower_both` | fold forearms, adduct, centre neck | rest |
| `bow` | head tilts down 0.5 rad, arms slightly forward, 1.2 s hold | rest |
| `greet` | nod, then 2-cycle right wave | rest |
| `call_staff` | look right/up, right hand up, 3 s hold | rest |

A new gesture interrupts the current one from the current pose. Every target is
clamped to the URDF limits (and logged if it had to be), and each move is
stretched so that no joint exceeds 0.8 × its URDF velocity limit (cosine profile).

Kinematic conventions of this URDF (checked by forward kinematics in
`test/test_gesture_engine.py`): shoulder pitch −1.57 = arm forward horizontal (the
arm cannot be raised above horizontal by pitch alone); shoulder roll = abduction
(left 0…1.40, right −1.40…0); elbow 0…2.27 bends the forearm backward when the arm
hangs, so a raised forearm (wave / hand up) is shoulder roll ≈ 1.35, pitch ≈ +1.45,
elbow ≈ +1.45; neck pan + = look left, neck tilt + = look down.

Neck commands (`/neck_command`):
`center`, `look_left`, `look_right`, `look_up`, `look_down`, `nod`, `shake`,
`pan_tilt <pan> <tilt>` (rad, clamped), `look_at <x> <y> <z>` (point in
`base_footprint`, metres; uses the head height from the URDF), `idle on` / `idle off`
(slow ±0.35 rad scanning while no gesture runs; off by default).

```bash
ros2 topic pub --once /arm_command std_msgs/String "data: wave_right"
ros2 topic pub --once /neck_command std_msgs/String "data: look_at 1.5 0.5 1.0"
```

## range_sensors_node

Turns each simulated ToF / ultrasonic ray grid into a `sensor_msgs/Range`
(REP 117: `+inf` = nothing in range, `-inf` = closer than `min_range`). Sensor
geometry (topics, frames, grid, range limits, mount height) is parsed from
`robot_description`, so `combini_description/urdf/sensors.xacro` is the only place
to change it.

| input (PointCloud2) | output (Range) | frame_id | radiation |
|---|---|---|---|
| `/tof/<side>/points` | `/range/tof_<side>` | `<side>_tof_link` | INFRARED |
| `/ultrasonic/<side>/points` | `/range/ultrasonic_<side>` | `<side>_ultrasonic_link` | ULTRASOUND |

`<side>` ∈ front, rear, left, right. Parameters: `noise` (true), `seed` (0; sensor
*i* uses `seed + i`), `reject_floor` (true), `floor_margin` (0.03 m).

Measurement model per message: keep rays inside the circular cone, drop hits less
than `floor_margin` above the floor plane, take the closest remaining hit in
[min, max], add N(0, σ(r)) with σ(r) = hypot(σ_abs, σ_rel·r)
(ToF 5 mm / 3 %, ultrasonic 10 mm / 1 %), clamp to [min, max].

Why point clouds instead of the bridged LaserScan: `ros_gz_bridge` converts a
multi-row gz LaserScan into `sensor_msgs/LaserScan` by keeping only the first
(lowest) row. Verified on this machine: 5 of 25 rays arrive, and they are the rays
that hit the floor (0.83 m for the ToF at 0.18 m height). The PointCloud2 carries
every ray.

Modelling assumptions and limits are listed in `combini_description/README.md`.
