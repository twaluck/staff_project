# Benchmark scenarios

Each `<name>.yaml` defines one reproducible experiment. The world for a
scenario (store layout + its static obstacles + its pedestrian models) is
pre-generated into `worlds/scenarios/<name>.world` by
`scripts/generate_store.py --all`. Pedestrians are moved at run time by
`combini_evaluation pedestrian_sim`, and tasks are executed and scored by
`combini_evaluation scenario_runner`.

All coordinates are in the **Gazebo world frame** (x across the store, y from
the entrance wall to the back wall); `tasks[].destination` names a key of the
layout's `destinations`.

```yaml
name: s03_crossing_customer        # must match the file name
description: ...                   # what is tested
hypothesis: ...                    # expected outcome, stated before running
layout: combini_store              # config/layouts/<layout>.yaml
seed: 0                            # default seed (overridable per run)
sensor_config: lidar               # lidar | no_lidar (sim-only LiDAR removed)
time_limit_s: 300                  # whole-run limit in sim seconds
pedestrians:
  - name: p1                       # model ped_<name> in the world
    behavior: cross                # waypoint | stand | cross
    waypoints: [[-2.0, -3.5], [2.0, -3.5]]
    speed: 1.0                     # m/s (walking ~0.8-1.3)
    mode: pingpong                 # waypoint: once | pingpong (default) | loop (closed polygon)
    start_delay: 0.0               # sim seconds before moving (waypoint)
    yaw: 0.0                       # stand: facing direction (rad)
    trigger_distance: 1.2          # cross: start when the robot is this close to trigger_point
                                   #   (the bridge stops only for returns < 0.65 m in a +/-25 deg cone)
    trigger_point: [0.0, -3.5]     # cross: default = midpoint of the crossing
    react_to_robot: false          # sidestep (up to avoid_offset m) when the robot is ahead
    avoid_offset: 0.7
    jitter: 0.1                    # seeded: speed x (1 +/- jitter), start_delay + U(0, 10*jitter) s
static_obstacles:
  - {name: box1, pose: [0.0, -2.0, 0.0], size: [0.5, 0.4, 0.4]}
tasks:
  - {destination: bento_shelf, timeout_s: 180, arrival_say: "..."}
```

| Scenario | Layout | What it probes |
|---|---|---|
| s00_empty_single_goal | combini_store | nominal guidance, no people |
| s01_empty_tour | combini_store | multi-goal tour, accumulated error |
| s02_static_obstacle_in_aisle | combini_store | lane controller cannot detour |
| s03_crossing_customer | combini_store | stop-wait-resume for a crossing person |
| s04_oncoming_yielding | combini_store | oncoming person who sidesteps |
| s05_oncoming_nonyielding | combini_store | oncoming person who does not yield |
| s06_browsing_customers | combini_store | standing customers near the approach lane |
| s07_crowd_6 | combini_store | 6 mixed customers, multi-goal |
| s08_no_lidar_tof_only | combini_store | real sensor suite only (no sim LiDAR) |
| s09_compact_crossing | combini_compact | narrow-aisle layout generalisation |
| s10_wide_l_mixed | combini_wide_l | L-shaped layout generalisation |
