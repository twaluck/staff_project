# Combini guidance robot: simulation environment and benchmark

This document describes the 3-D simulation environment, the benchmark
scenarios and the metrics used to evaluate the customer-guidance robot. It
also lists the modelling assumptions that limit what simulation results can
claim. Package READMEs give implementation detail:
[combini_description](../src/combini_description/README.md) (robot model,
sensors, drives), [combini_control](../src/combini_control/README.md)
(gestures, range-sensor model), [layouts](../src/combini_simulation/config/layouts/README.md),
[scenarios](../src/combini_simulation/config/scenarios/README.md) and
[results](../results/README.md).

## 1. Task

A customer asks the robot where a product is ("onigiri wa doko?"). The robot
guides the customer from its current position to the matching fixture and
faces it. Meanwhile it must stay safe around other customers in narrow aisles.
The system under test is the guidance controller in
`combini_brain/bridge_node.py`. It accepts a named destination over HTTP,
plans on a lane graph (centre aisle + one lateral approach per destination,
`store_routes.plan_route`) and tracks the route with a proportional
controller. It stops when the forward ±25° LiDAR cone has a return closer
than 0.65 m, resumes after the cone has been clear for 1 s, and gives up
after 20 s (`blocked`).

## 2. Architecture

```
config/layouts/<layout>.yaml ─┐            (single source of truth)
config/scenarios/<s>.yaml ────┤
                              ▼
          scripts/generate_store.py --all
              │  worlds/<layout>.world, worlds/scenarios/<s>.world
              │  maps/<layout>_gt.{pgm,yaml}, *_semantic.json (collision boxes, destinations)
              ▼
 ┌──────────────── ros2 launch combini_evaluation scenario.launch.py scenario:=<s> ───────────────┐
 │ gz sim (headless) ── ros_gz_bridge ── /scan /odom /imu /image_raw /range/* /clock               │
 │ bridge_node (controller under test, HTTP :port) ── /cmd_vel                                     │
 │ pedestrian_sim ── /world/combini_store/set_pose_vector, /pedestrians/ground_truth               │
 │ scenario_runner ── HTTP navigate/status, ground truth /world/combini_store/dynamic_pose/info     │
 │        └─> results/<s>/<run_id>/{run.json, tasks.csv, trajectory.csv}                          │
 └────────────────────────────────────────────────────────────────────────────────────────────────┘
          run_benchmark (scenarios × seeds, isolated)  →  analyze_results (tables, CIs, figures)
```

## 3. Frames

* **world**: Gazebo world frame. x runs across the store and y runs from the
  entrance wall to the back wall.
* **odom**: entrance-relative frame of the robot at its spawn pose. For the
  default spawn (0, −7, +90°): `odom_x = world_y + 7`, `odom_y = −world_x`,
  `odom_yaw = world_yaw − 90°`. Destinations and the lane graph use this
  frame (`combini_brain/store_layout.py` converts between the two).
* **map** (ground-truth maps): aligned with odom at spawn; 0.05 m/cell.

## 4. Store layouts

| layout | size | character | destinations |
|---|---|---|---|
| `combini_store` | 18 × 18 m | original hand-built store (collision geometry identical), 4 single-sided shelves, fridges, cashier, ATM, hot food, magazines | 10 |
| `combini_compact` | 12 × 14 m | 3 rows of double-sided gondolas (12 faces), narrow 1.19 m side aisles, 6 end caps, 8 fridges | 10 |
| `combini_wide_l` | 20 × 16 m | L-shaped fridge wall (13 fridges), mirrored service zone, asymmetric gondola rows, 1.59 m side aisles, stops facing ±x / −y | 10 |

All three are generated from YAML specs by `scripts/generate_store.py`
(pure Python + PyYAML). Generation is deterministic: the same YAML and seed
give byte-identical worlds. Every shelf, fridge and rack is populated with
procedurally modelled products (bags, boxes, cup noodles, bottles, onigiri,
bento, magazines). Each product carries a `gz-sim-label-system` semantic
label (1 onigiri … 10 hot_food, 20 person, 30 fixture), so the
`perception_gt:=true` cameras produce pixel-aligned bounding boxes and
segmentation for detection datasets. Products are visual-only, and each
shelf level is merged into a few meshes so that CPU-only rendering stays
real-time.

## 5. Robot and sensors

The robot model and its simulated sensor suite (Pi camera, IMU, 4× ToF,
4× ultrasonic, the simulation-only 360° LiDAR, and optional ground-truth
cameras) are described in
[combini_description/README.md](../src/combini_description/README.md), with
noise models and measured drive behaviour. Build switches (launch arguments
of `combini_simulation/gazebo.launch.py`): `sim_lidar`, `range_sensors`,
`drive:=diff|mecanum`, `perception_gt`, `layout`, `world`, `spawn_*`,
`bridge_port`.

## 6. Simulated customers

Customers are human-proxy models (two legs, torso, arms, head; 1.65 m) that
the 0.33 m LiDAR plane sees as two leg returns. They are static models
teleported each tick by `pedestrian_sim` through one
`set_pose_vector` request. This was verified to update the LiDAR, the
cameras and the range sensors. Motion is a deterministic function of the
scenario, the seed and the robot's trajectory
(`combini_evaluation/pedestrians.py`):

* `waypoint`: walk a polyline (`once`, `pingpong`, `loop`);
* `stand`: browse in place with a small sway;
* `cross`: wait until the robot is within `trigger_distance` of a point, then
  cross (the classic cut-in test);
* `react_to_robot`: sidestep up to `avoid_offset` while the robot is ahead.
* `contact_avoidance` (default on, added after benchmark v2): customers never
  walk into the robot. A distracted customer notices the robot only
  `notice_distance` (1.5 m) ahead and sidesteps. A step that would bring
  any customer within 0.62 m of the robot centre (its circumscribed radius
  plus a person's radius) while approaching it is cancelled, so the customer
  pauses. Without it, teleported customers walk straight through the robot,
  which is unrealistic and inflates collision counts. v1/v2 ran without it.

The pedestrian clock starts when the first task is accepted, so start-up
latency does not change what the robot meets. Seeds vary speed (±jitter),
start delay and sway phase.

**Pitfall (fixed, kept for reproducibility).** gz.transport13's Python
`Node.request()` holds the GIL for the whole blocking call. With a
`dynamic_pose/info` subscription in the same process, the subscription
callback stalls gz-transport's receive thread waiting for the GIL, so the
service reply is never delivered and the request times out. Each timeout
also freezes the node's ROS timer. In the first benchmark (v1) this cut the
customer update rate from 20 Hz to 1.5–5 Hz, and 20–80 % of requests
failed. `pedestrian_sim` now sends poses from a child process that has no
subscriptions. Re-measured on s05: 2588 requests, 0 failures, 20.2 Hz.
`run.json` records `pedestrian_ticks`, `pedestrian_set_pose_sent` and
`pedestrian_set_pose_failures`. Reject any run whose failure rate is not
≈ 0, or whose ticks fall well below 20 × the simulated duration. The v1
results are kept, marked invalid, in `results/_archive/`. The same binding
limitation applies to `evaluation_markers` (the visualisation helper only;
it has a 50 ms timeout and is off in benchmark runs).

## 7. Scenarios

See [config/scenarios/README.md](../src/combini_simulation/config/scenarios/README.md).
Each scenario states a hypothesis before it is run. s00–s08 use the
original store, s09 the compact layout and s10 the wide layout.

## 8. Metrics

Definitions are in `combini_evaluation/metrics.py` (unit-tested with
hand-computed cases). All metrics come from ground truth at 10 Hz in sim time:

| metric | definition |
|---|---|
| success | bridge outcome `arrived` and final position error ≤ 0.25 m and heading error ≤ 15° |
| time_to_goal_s | sim time from request acceptance to the terminal state |
| path_length_m | ground-truth path length |
| reference_length_m | lane-graph route length from the task start (shortest legal path) |
| path_efficiency | reference / actual |
| SPL | success × reference / max(reference, actual) (Anderson et al., 2018) |
| final_pos_error_m, final_yaw_error_deg | ground-truth goal error |
| min_ped_clearance_m | min gap between the robot footprint (0.46 × 0.57 m incl. arms) and customer discs (r = 0.25 m) |
| min_fixture_clearance_m | min gap between footprint and the world's collision boxes |
| ped/fixture collisions | entries into clearance ≤ 0 (0.05 m hysteresis) |
| ped_near_misses | entries into customer clearance < 0.30 m |
| personal_space_s | time with customer clearance < 0.45 m (Hall's intimate zone) |
| n_stops, wait_time_s | episodes / time in `waiting_for_clearance` |
| odom_drift_m | ‖wheel odometry − ground truth‖ at the end of the task |
| cmd_v/w_variation | Σ\|Δ command\| per second (smoothness) |

`analyze_results` reports success rates with 95% Wilson intervals, and
mean ± std for everything else, per (scenario, layout, sensor config,
controller).

## 9. Running

```bash
cd ~/Downloads/combini_robot_ws
source /opt/ros/jazzy/setup.bash && export PATH=/usr/bin:$PATH   # the shell's venv lacks ROS deps
colcon build --symlink-install && source install/setup.bash

# watch one scenario with the Gazebo GUI (results still written to ./results)
ros2 launch combini_evaluation scenario.launch.py scenario:=s03_crossing_customer headless:=false

# the benchmark: all scenarios x 5 seeds, headless, then the tables/figures
ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4
ros2 run combini_evaluation analyze_results          # results/summary.md, results/figures/

# after editing a layout or scenario YAML
/usr/bin/python3 src/combini_simulation/scripts/generate_store.py --all && colcon build --symlink-install

# tests (no simulator needed)
for p in combini_brain combini_control combini_evaluation; do (cd src/$p && /usr/bin/python3 -m pytest -q test); done
```

Runs use their own `ROS_DOMAIN_ID`, `GZ_PARTITION` and bridge port, so they
never interfere with a simulator or `bridge_node` you are running yourself
(default port 5000).

### Controller modes

`bridge_node` has two navigation modes (ROS parameter `navigation_mode`; the
`controller:=` argument of `scenario.launch.py`; `run_benchmark --controller`).
Results record the mode as `controller` = `bridge_stop` / `bridge_replan`.

| mode | behaviour when the forward cone (±25°, < 0.65 m) is blocked |
|---|---|
| `stop` (baseline, the original controller) | wait; resume after 1 s clear; `blocked` after 20 s |
| `replan` (default) | wait 3 s, then plan a path around the current LiDAR returns on an occupancy grid of the layout's walls and fixtures (A*, 0.1 m cells, ≥ 0.36 m from obstacles; `combini_brain/grid_planner.py`). The path is a sidestep or another aisle. Follow it with the same safety stop; `blocked` after 20 s of cumulative waiting or 8 replans. Requests from off the surveyed lanes are planned on the grid instead of being rejected. |

In `replan` mode the robot also looks 3 m ahead along its heading (±0.40 m). A
return there that is not a known wall or fixture, such as an oncoming customer,
triggers a replan at once, so the robot moves aside before the 0.65 m stop. For
this replan the strip between the obstacle and the robot also counts as
blocked, because the person may be walking towards it. Replanned paths end
on the destination's surveyed approach (the last 0.8 m of its lane). The
robot therefore still arrives alongside the shelf and turns to face it,
instead of driving at it head-on and tripping the safety stop.

**Attention chime.** With `chime` (`auto`: on with `replan`, off with `stop`)
the robot publishes `/robot/chime` when it meets an unknown obstacle ahead or
has to stop for one, at most every 4 s. `chime_node` plays a soft three-note
"ti-ni-ni" (audible only with the GUI). `evaluation_markers` flashes a yellow
sphere above the robot. Walking customers within 6 m hear it, look up after
0.6 s, and for 8 s yield like an attentive customer (they notice the robot at
2 m instead of 1.5 m and step aside). Browsing customers stay put and the
robot goes round them. `tasks.csv` counts `n_chimes`. Use `--chime false` with
`--controller replan` to measure what the chime adds.

The grid holds only the layout. Scenario obstacles and customers enter only
through the LiDAR, so the robot has no oracle knowledge of them. The robot
pose is still the oracle (assumption 1).

```bash
# compare the two modes on every scenario
ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4 --controller stop
ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4 --controller replan
ros2 run combini_evaluation analyze_results   # one row per scenario x controller
```

## 10. Validity: assumptions to state in the paper

1. **Oracle localisation.** `bridge_node` takes the robot pose from Gazebo
   ground truth (`/world/combini_store/dynamic_pose/info`), not from an
   estimator. Results are therefore an upper bound for the guidance and
   safety logic. Localisation error is not included.
2. **The LiDAR is simulation-only.** The real robot has no LiDAR. The
   controller's obstacle stop uses `/scan`, so the no-LiDAR configuration
   (s08) shows that the real sensor suite is not yet used for safety.
3. **The drive is skid steer, not mecanum.** The default `drive:=diff` turns
   about 45% less than commanded and its wheel odometry over-reports rotation
   (≈ 1.9× per 90° turn; `odom_drift_m` ≈ 5–6 m after one 11.7 m guidance
   run). `drive:=mecanum` exists, but its rollers are ideal.
4. **Wall-clock controller.** `bridge_node` times its control loop, its 1 s
   clear time and its 20 s give-up in wall time. Headless real-time factor
   on the development machine (4 cores, no GPU) is ≈ 1.0 with the store
   alone, and ≈ 0.75–1.0 with customers and the runner. A slower machine
   changes the controller's timing relative to the world. `run.json`
   records the real-time factor of every run.
5. **Kinematic customers.** Customers follow scripted paths and only the
   simple sidestep reaction. They do not model human-robot interaction
   dynamics. Teleported customers can overlap the robot (counted as
   collisions). Customers are updated at 20 Hz in simulation time.
   `set_pose` updates that fail are superseded by the next tick and
   counted in `run.json` (0 in the v2 runs; see §6).
6. **Range-sensor fidelity.** See the assumptions in the
   combini_description README (ray grids, no multipath or reflectance
   effects, a 3 cm floor-rejection band).
7. **Single machine.** All numbers come from one CPU-only machine with
   software rendering.

## 11. Extending

* New store: copy a layout YAML, edit fixtures, destinations and lanes,
  run `generate_store.py --all`. `test_store_routes` checks route clearance
  for every destination pair of every layout.
* New scenario: add `config/scenarios/<name>.yaml` (state its hypothesis),
  then regenerate. `test_scenarios` checks that it loads, that its
  destinations exist and that customers are not inside fixtures.
* New controller: implement the same HTTP API (`POST /command`
  `{action: navigate|stop, destination, request_id}`, `GET /status`) or add a
  `controller` branch in `scenario_runner`. Every metric then applies
  unchanged.

## 12. First results (benchmark v2, seed 0, `bridge` controller)

These numbers come from one seed per scenario, so they are a smoke test of
the benchmark, not paper statistics. The 95 % Wilson intervals are
correspondingly wide: a single success gives [0.21, 1.00]. For the paper,
run `--seeds 0-9` or more. All 7 customer runs passed the validity check
(customer updates at 20.1–20.3 Hz, 0 of 26 013 `set_pose` requests failed).
Full table: `results/summary.md`. Figures: `results/figures/`.

| scenario | success | time [s] | min ped. clr. [m] | min fix. clr. [m] | stops | outcome / note |
|---|---|---|---|---|---|---|
| s00 empty, one goal | 1/1 | 84.1 | – | 0.11 | 0 | SPL 1.00, pos. err. 0.18 m |
| s01 empty tour (4 goals) | 3/4 | 110 ± 36 | – | 0.27 ± 0.15 | 0 | entrance: `waypoint_timeout` (F3) |
| s02 box in the aisle | 0/1 | 39.2 | – | 0.51 | 1 | `blocked` after 20 s; no detour (expected) |
| s03 customer cuts in | 1/1 | 85.9 | 0.39 | 0.11 | 1 | waited 1.7 s, then completed |
| s04 oncoming, yields | 1/1 | 126.4 | 0.14 | 0.36 | 0 | near miss: no stop, customer sidestepped |
| s05 oncoming, does not yield | 1/1 | 127.8 | 0.00 | 0.36 | 1 | **collision** with a stopped robot (F4) |
| s06 browsing customers | 2/2 | 93 ± 12 | 0.14 ± 0.09 | 0.11 | 0 | 2 near misses passing customers who stand still |
| s07 crowd of 6 | 2/3 | 111 ± 22 | 0.32 ± 0.16 | 0.21 ± 0.13 | 0.67 | cashier: `blocked` by a customer standing in the lane |
| s08 no LiDAR | 0/1 | – | – | – | – | rejected: controller requires `/scan` (F5) |
| s09 compact store, cut-in | 1/1 | 80.3 | 0.38 | 0.16 | 1 | waited 1.7 s, then completed |
| s10 wide L-shaped store | 1/2 | 176 ± 100 | 0.59 ± 0.05 | 0.41 ± 0.09 | 0 | entrance: `waypoint_timeout` (F3) |

Findings so far (each needs confirming over several seeds):

* **F1 Odometry.** Wheel odometry drifts 4–14 m per task (`odom_drift_m`),
  because the skid-steer base slips and the odometry over-counts rotation
  (§10.3). Any method that localises from odometry alone would fail in
  this store. The oracle pose in `bridge_node` hides this.
* **F2 Clearance when turning in place.** When the robot turns in place in
  front of a shelf, its corners come within 0.11 m of the fixture (s00,
  s03, s06). The route clearance test checks the lanes, not the footprint
  swept during the final turn.
* **F3 Dead zone in the final approach.** In `_drive_to` the forward
  speed is `0.18 · distance`, which is about 0.02 m/s at 0.12 m. The
  skid-steer base does not move at that command. Final alignment only
  starts inside 0.10 m, so the robot stays about 0.12 m from the goal,
  repeatedly turning towards it, until the wall-clock waypoint timeout.
  This happened at the entrance in s01 and s10 (in v1 the s10 entrance
  succeeded, so it is intermittent). Candidate fixes: a minimum approach
  speed (≈ 0.05 m/s), or starting the final alignment at
  `POSITION_TOLERANCE` (0.18 m).
* **F4 Stop-only safety.** The rule "stop if the ±25° cone has a return
  under 0.65 m" handles a cut-in (s03, s09: one stop each, then success).
  It does nothing about a customer who keeps walking into a stopped robot
  (s05). It also lets the robot pass customers who are side-on within
  0.14 m (s04, s06), because they are outside the cone. A
  personal-space-aware planner is the obvious next step.
* **F5 The real sensors are not used for safety.** Without the
  simulation-only LiDAR, the controller refuses every task. The ToF and
  ultrasonic range sensors are published but unused.
* **Harness.** Customer motion in the v1 benchmark was invalid (GIL
  deadlock, §6). It was fixed and re-run as v2, and the analysis now
  excludes such runs automatically.
