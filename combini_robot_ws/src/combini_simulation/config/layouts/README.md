# Store layouts

Each `<name>.yaml` is the single source of truth for one store. From it,
`scripts/generate_store.py --all` derives:

- the Gazebo world (`worlds/<world_file>`),
- the ground-truth occupancy map and semantic JSON
  (`combini_navigation/maps/<name>_gt.{pgm,yaml}`, `<name>_gt_semantic.json`),
- every scenario world that uses the layout (`worlds/scenarios/`).

At run time, `combini_brain.store_layout` (selected by `$COMBINI_LAYOUT` or
`layout:=`) gives `bridge_node`, `store_routes`, the evaluation markers and
the scenario runner the same destinations, lanes and spawn pose. Never edit a
generated world by hand.

## Schema

| key | meaning |
|---|---|
| `name` | layout id (= file name) |
| `world_name` | always `combini_store`, so the gz topics `/world/combini_store/...` stay fixed |
| `world_file` | output file name under `worlds/` |
| `description`, `seed` | free text; RNG seed for the product arrangement |
| `spawn` | `{x, y, yaw}` robot spawn pose, **world frame** (defines the odom frame) |
| `walls` | `x_min, x_max, y_min, y_max, thickness, height, door {x_min, x_max}` (the door gap is in the `y_min` wall) |
| `appearance` | `floor` (tiles/plain), `ceiling`, `shadows`, `point_lights`, `ceiling_panels`, `products`, `product_granularity` (level/facing) |
| `includes` | extra `model://` includes |
| `fixtures` | list of `{name, type, category, pose [x, y, 0], size [sx, sy, sz], facing, params}`, world frame, axis-aligned; `facing` = world direction (`+x, -x, +y, -y`) of the customer side. Types: shelf, fridge, counter, atm, hot_counter, magazine_rack, endcap, checkout_queue_rope, promo_stand, trash_bin, basket_stack |
| `destinations` | `{key: {x, y, yaw, name_ja, name_en, fixture}}` guidance stops in the **entrance-relative odom frame** |
| `lanes.aisle` | `{y, x_min, x_max}` centre aisle (odom frame) used by `store_routes.plan_route`; every destination is reached by a lateral approach from it |

Frames: world = Gazebo; odom = robot frame at spawn. For spawn (0, −7, +90°):
`odom_x = world_y + 7`, `odom_y = −world_x`, `odom_yaw = world_yaw − 90°`.

## Workflow

```bash
/usr/bin/python3 src/combini_simulation/scripts/generate_store.py --all   # deterministic; prunes unused assets
colcon build --symlink-install                                            # installs new meshes/worlds
cd src/combini_brain && /usr/bin/python3 -m pytest -q test                # route clearance for every layout
```
