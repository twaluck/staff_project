# combini_description

URDF (xacro) of the combini customer-guidance robot and its Gazebo Harmonic
(gz-sim 8) sensor / actuator configuration.

| file | content |
|---|---|
| `urdf/combini_robot.urdf.xacro` | base, wheels, torso, 2-DOF neck, head, sensor mounts, build arguments |
| `urdf/arms.xacro` | two 4-DOF arms |
| `urdf/sensors.xacro` | sensor links + simulated ToF / ultrasonic ray sensors, SIM-ONLY LiDAR mount |
| `urdf/gazebo.xacro` | drive plugin, joint controllers, camera / LiDAR / IMU sensors, perception ground truth |
| `launch/view_robot.launch.py` | RViz + joint_state_publisher_gui |
| `launch/view_robot_gestures.launch.py` | RViz + `combini_control/gesture_node` publishing `/joint_states` (no simulator) |

## Build arguments

`xacro urdf/combini_robot.urdf.xacro <name>:=<value>`; `combini_simulation/launch/gazebo.launch.py`
exposes the same names as launch arguments.

| arg | default | effect |
|---|---|---|
| `sim_lidar` | `true` | 360° gpu_lidar on `/scan` at `sim_lidar_link` (0.33 m). **The real robot has no LiDAR**; `false` removes link, mast and sensor (real sensor suite, LiDAR ablation). |
| `drive` | `diff` | `diff`: gz DiffDrive with front+rear joint per side (4-wheel skid steer, historical behaviour). `mecanum`: gz MecanumDrive, `/cmd_vel` `linear.y` strafes. |
| `range_sensors` | `true` | 4× ToF + 4× ultrasonic ray sensors (`false` keeps only the visual links). |
| `perception_gt` | `false` | ground-truth bounding-box + semantic-segmentation cameras co-located with the Pi camera. |
| `imu_system` | `true` | load `gz-sim-imu-system` from the robot. The launch file sets it to `false` automatically if the world already loads it (otherwise `/imu` would publish twice). |

## Simulated sensor suite

| sensor (real part) | gz implementation | ROS topic(s) | frame_id | rate | range / FoV | noise |
|---|---|---|---|---|---|---|
| Pi Camera Module 3 | `camera` 640×480 | `/image_raw`, `/camera_info` | `camera_optical_link` | 30 Hz | 80° H, 0.05–12 m clip | σ 0.005 (pixel) |
| BNO055 IMU | `imu` | `/imu` | `imu_link` | 100 Hz | – | gyro σ 0.002 rad/s, acc σ 0.017 m/s² |
| 4× VL53L0X ToF | `gpu_lidar` 7×7 rays | `/range/tof_<side>` (`sensor_msgs/Range`, INFRARED); raw rays `/tof/<side>/points` | `<side>_tof_link` | 15 Hz | 0.03–2.0 m, 25° cone | σ = hypot(5 mm, 3 %·r) |
| 4× HC-SR04 ultrasonic | `gpu_lidar` 9×9 rays | `/range/ultrasonic_<side>` (ULTRASOUND); raw rays `/ultrasonic/<side>/points` | `<side>_ultrasonic_link` | 10 Hz | 0.02–4.0 m, 30° cone | σ = hypot(10 mm, 1 %·r) |
| none (SIM-ONLY) 2D LiDAR | `gpu_lidar` 720 rays | `/scan` | `sim_lidar_link` | 10 Hz | 0.12–20 m, 360° | none |
| perception ground truth (`perception_gt:=true`) | `boundingbox_camera` (visible 2D) + `segmentation` (semantic) | `/perception_gt/boxes` (`vision_msgs/Detection2DArray`), `/perception_gt/boxes/image`, `/perception_gt/semantic/labels_map`, `/perception_gt/semantic/colored_map` | `camera_optical_link` (boxes: `combini_robot/head_link/gt_boxes`, aliased to the optical frame by a static TF) | 5 Hz | same intrinsics as `/image_raw` | – |

`<side>` ∈ front, rear, left, right. ToF sensors are 0.18 m above the floor, ultrasonic
sensors 0.11 m. All sensors set `<gz_frame_id>` so `header.frame_id` is the URDF link
(Gazebo would otherwise use `combini_robot/<lumped link>/<sensor>`, which is not in TF).
The single-number ranges are produced by `combini_control/range_sensors_node`
(see `combini_control/README.md` for the measurement model).

Perception ground truth uses the label ids set with `gz-sim-label-system` plugins in
the world (1 onigiri, 2 bento, 3 snack, 4 candy, 5 cup_noodle, 6 drink_bottle, 7 milk,
8 water, 9 magazine, 10 hot_food, 20 person, 30 shelf/fixture). `class_id` in
`Detection2DArray` is that label id as a string; `labels_map` holds the label id per
pixel (all three channels). Boxes, masks and `/image_raw` are pixel-aligned (same pose,
FoV and resolution). To record a dataset:

```bash
ros2 bag record /image_raw /camera_info /perception_gt/boxes /perception_gt/semantic/labels_map /tf /tf_static
```

## Drive models

| | `drive:=diff` (default) | `drive:=mecanum` |
|---|---|---|
| plugin | `gz-sim-diff-drive-system`, 2 joints per side | `gz-sim-mecanum-drive-system` |
| geometry in plugin | wheel separation 0.31 m (kept from the original model; geometric track is 0.40 m), r = 0.07 m | separation 0.40 m, wheelbase 0.36 m, r = 0.07 m |
| wheel contact | cylinder, isotropic friction | sphere, `mu`=1 along the roller axis `fdir1` (expressed in `base_footprint`), `mu2`=0 across it, X layout as in the gz-sim `mecanum_drive.sdf` demo |
| `linear.y` | ignored | strafes |

Measured in headless sim (commands held for 3 s wall time; "ideal" = command × elapsed sim time):

| command | diff: ground truth / `/odom` / ideal | mecanum: ground truth / `/odom` / ideal |
|---|---|---|
| `linear.y=+0.2` | 0.000 / 0.000 / 0.345 m lateral | 0.476 / 0.476 / 0.475 m lateral |
| `linear.y=-0.2` | 0.000 / 0.000 / −0.458 m | −0.483 / −0.483 / −0.483 m |
| `linear.x=+0.3` | 0.709 / 0.708 / 0.707 m forward | 0.610 / 0.609 / 0.609 m |
| `angular.z=+0.5` | 35.2° / 64.1° / 64.1° yaw | 55.2° / 55.2° / 55.1° |

Skid steering makes the diff-drive robot turn ~45 % less than commanded while its wheel
odometry reports the commanded rotation (the 0.31 m separation in the plugin is
narrower than the real track, and the wheels slip). Use ground truth, not `/odom`,
for metrics. The mecanum model has ideal, slip-free rollers, so its odometry is
optimistic compared with a real mecanum base.

## Modelling assumptions (state these in the paper)

* **LiDAR is simulation-only.** Experiments that claim real-robot behaviour must use
  `sim_lidar:=false` (camera + IMU + 8 range sensors only).
* **Range sensors are ray grids.** Each sensor is a gpu_lidar grid (ToF 7×7, 4.2° pitch;
  ultrasonic 9×9, 3.75° pitch) clipped to a circular cone. The reported range is the
  closest hit, plus Gaussian noise from datasheet-level accuracy. Not modelled:
  ultrasonic beam-lobe weighting, specular misses on angled surfaces, multipath,
  cross-talk between the four HC-SR04s, ToF dependence on target reflectance and
  ambient IR, sensor latency and timing budget.
* **Floor rejection.** Hits less than 3 cm above the floor plane are discarded (rendered
  floor hits at grazing angles wobble by several mm, and a 1 cm floor mat reads as
  1.7–2.1 cm). Obstacles lower than 3 cm are therefore invisible, and obstacles of 3–10 cm
  are detected only where a ray crosses them above the band (vertical ray spacing ≈
  pitch × distance, about 5 cm at 0.8 m for the ultrasonic sensors). Verified: a 6 cm box
  0.80 m to the left reads 0.803 m (ultrasonic) and 0.816 m (ToF).
* **Rendering sees visuals.** gpu_lidar and cameras hit visual geometry, including
  visual-only glass panes. A real IR ToF mostly passes through glass, while ultrasonic
  and LiDAR behave inconsistently on it.
* **Bridge caveat.** `ros_gz_bridge` converts a multi-row gz LaserScan into a ROS
  LaserScan by keeping only the first (lowest) row, so the ToF / ultrasonic grids are
  bridged as PointCloud2 instead (`/tof/<side>/points`, `/ultrasonic/<side>/points`).
* Joint states are published at 100 Hz (`update_rate`), not on every 1 ms physics step
  as before. This does not change behaviour, and it removes ~1 kHz `/joint_states` + `/tf`
  traffic.

## Simulation cost

See the measurement table in this README's final section (filled in from headless runs
on the 4-core, no-GPU development machine).
