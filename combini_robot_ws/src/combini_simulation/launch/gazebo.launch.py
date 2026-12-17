"""
gazebo.launch.py  (combini_simulation)
=======================================
Launches Gazebo Harmonic + the combini robot URDF + ros_gz_bridge (+ the
gesture node, range-sensor republisher and evaluation markers).

Robot / sensor configuration (all forwarded to the xacro):
  sim_lidar:=true|false        SIM-ONLY 360° LiDAR on /scan (real robot has none)
  drive:=diff|mecanum          base controller; mecanum makes /cmd_vel linear.y strafe
  range_sensors:=true|false    4× ToF + 4× ultrasonic → /range/{tof,ultrasonic}_<side>
                               (raw ray grids: /{tof,ultrasonic}/<side>/points)
  perception_gt:=true|false    ground-truth 2D boxes + semantic segmentation camera
                               (/perception_gt/boxes vision_msgs/Detection2DArray,
                                /perception_gt/semantic/{labels_map,colored_map} Image)

World / spawn:
  layout:=combini_store        uses worlds/<layout>.world (combini_store falls back to
                               worlds/store.world); exported as COMBINI_LAYOUT to nodes
  world:=/path/file.world      explicit world file, overrides layout
  spawn_x/spawn_y/spawn_yaw    world-frame spawn pose (default 0, -7, 1.5708)
  headless:=true|false         server only with off-screen rendering (false: the GUI
                               starts once the robot is spawned)

Helpers:
  start_gesture:=true|false    combini_control gesture_node (/arm_command, /neck_command)
  start_markers:=true|false    combini_brain evaluation_markers (destination markers)
  bridge_port:=<port>          exported as COMBINI_BRIDGE_PORT (bridge_node HTTP port
                               read by bridge_node / evaluation_markers); empty =
                               inherit the environment, else default 5000. Use a
                               non-5000 port for benchmark runs (e.g. 5100 + domain id)

Defaults reproduce the historical setup (diff drive, LiDAR on, store world,
spawn at the entrance facing +y) plus the range sensors and IMU.

Usage:
  ros2 launch combini_simulation gazebo.launch.py
  ros2 launch combini_simulation gazebo.launch.py headless:=true sim_lidar:=false
  ros2 launch combini_simulation gazebo.launch.py drive:=mecanum perception_gt:=true
"""

import fcntl
import os
import re
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
    RegisterEventHandler, SetEnvironmentVariable, TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

RANGE_SIDES = ('front', 'rear', 'left', 'right')
ARM_NECK_JOINTS = (
    'neck_pan_joint', 'neck_tilt_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_elbow_joint', 'left_wrist_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
    'right_elbow_joint', 'right_wrist_joint',
)


def _acquire_simulator_lock(_context):
    # Hold the lock for the life of ros2 launch, including Nav2 bringup.
    global _simulator_lock
    lock_path = Path(tempfile.gettempdir()) / f"combini-gazebo-{os.getuid()}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    lock_file = os.fdopen(fd, "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError(
            "The store simulator is already running. Stop it or use start_simulator:=false."
        ) from None
    _simulator_lock = lock_file


def _as_bool(context, name):
    return LaunchConfiguration(name).perform(context).strip().lower() == 'true'


def _resolve_world(context, pkg_sim):
    """Explicit world:= wins; otherwise worlds/<layout>.world."""
    explicit = LaunchConfiguration('world').perform(context).strip()
    if explicit:
        if not os.path.isfile(explicit):
            raise RuntimeError(f"world file not found: {explicit}")
        return explicit
    layout = LaunchConfiguration('layout').perform(context).strip() or 'combini_store'
    candidates = [os.path.join(pkg_sim, 'worlds', f'{layout}.world')]
    if layout == 'combini_store':
        # The default layout is committed as worlds/store.world.
        candidates.append(os.path.join(pkg_sim, 'worlds', 'store.world'))
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise RuntimeError(
        f"no world for layout '{layout}' (looked for {candidates}); "
        "generate it with scripts/generate_store.py or pass world:=")


def _world_loads_imu_system(world_path):
    """True if the world itself loads gz-sim-imu-system (then the robot must not)."""
    try:
        text = Path(world_path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return False
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)  # ignore commented-out plugins
    return 'gz-sim-imu-system' in text or 'gz::sim::systems::Imu"' in text


def _launch_setup(context):
    pkg_sim = get_package_share_directory('combini_simulation')
    pkg_desc = get_package_share_directory('combini_description')

    world = _resolve_world(context, pkg_sim)
    layout = LaunchConfiguration('layout').perform(context).strip() or 'combini_store'
    headless = _as_bool(context, 'headless')
    sim_lidar = _as_bool(context, 'sim_lidar')
    range_sensors = _as_bool(context, 'range_sensors')
    perception_gt = _as_bool(context, 'perception_gt')
    drive = LaunchConfiguration('drive').perform(context)
    imu_system = not _world_loads_imu_system(world)

    # ── Robot URDF via xacro ──────────────────────────────────────────────
    urdf_xacro = os.path.join(pkg_desc, 'urdf', 'combini_robot.urdf.xacro')
    xacro_args = (f' sim_lidar:={str(sim_lidar).lower()} drive:={drive}'
                  f' range_sensors:={str(range_sensors).lower()}'
                  f' perception_gt:={str(perception_gt).lower()}'
                  f' imu_system:={str(imu_system).lower()}')
    robot_description = ParameterValue(
        Command(['xacro ', urdf_xacro, xacro_args]), value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        name='robot_state_publisher', output='screen',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
    )

    # ── Gazebo Harmonic (gz sim) ──────────────────────────────────────────
    # The server always runs on its own. With the GUI, `gz sim -g` is started
    # only after the robot has been spawned: a GUI that loads the scene
    # before the spawn can miss the new entity, leaving the robot absent from
    # the 3D view and the entity tree although it exists in simulation.
    gz_cmd = ['gz', 'sim', '-r', '-s']
    if headless:
        gz_cmd += ['--headless-rendering']
    gazebo = ExecuteProcess(cmd=gz_cmd + [world], output='screen', name='gazebo')

    # ── Spawn robot into Gazebo (wait 3 s for world to load) ─────────────
    spawn_node = Node(
        package='ros_gz_sim', executable='create', name='spawn_combini_robot',
        output='screen',
        arguments=[
            '-name', 'combini_robot', '-topic', 'robot_description',
            '-x', LaunchConfiguration('spawn_x').perform(context),
            '-y', LaunchConfiguration('spawn_y').perform(context),
            '-z', '0.20',
            '-Y', LaunchConfiguration('spawn_yaw').perform(context),
        ],
    )
    spawn_robot = TimerAction(period=3.0, actions=[spawn_node])
    gui_actions = []
    if not headless:
        gui = ExecuteProcess(cmd=['gz', 'sim', '-g'], output='screen', name='gazebo_gui')
        gui_actions = [
            RegisterEventHandler(OnProcessExit(target_action=spawn_node, on_exit=[
                TimerAction(period=1.0, actions=[gui])])),
            # closing the window ends the launch, as with the combined `gz sim`
            RegisterEventHandler(OnProcessExit(target_action=gui, on_exit=[
                EmitEvent(event=Shutdown(reason='Gazebo GUI closed'))])),
        ]

    # ── ROS–Gazebo topic bridge ───────────────────────────────────────────
    # Format: gz_topic@ros_msg_type[gz_msg_type   ([ gz→ROS, ] ROS→gz, @ both)
    bridged = [
        '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
        '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
        '/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
        '/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
    ]
    if sim_lidar:
        bridged.append('/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan')
    if range_sensors:
        # Full ray grids as PointCloud2 (the LaserScan bridge would keep only
        # the lowest row of these multi-row gpu_lidars); range_sensors_node
        # turns each into sensor_msgs/Range on /range/<kind>_<side>.
        for kind in ('tof', 'ultrasonic'):
            bridged += [f'/{kind}/{side}/points@sensor_msgs/msg/PointCloud2'
                        '[gz.msgs.PointCloudPacked' for side in RANGE_SIDES]
    if perception_gt:
        bridged += [
            '/perception_gt/boxes@vision_msgs/msg/Detection2DArray'
            '[gz.msgs.AnnotatedAxisAligned2DBox_V',
            '/perception_gt/boxes/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/perception_gt/semantic/labels_map@sensor_msgs/msg/Image[gz.msgs.Image',
            '/perception_gt/semantic/colored_map@sensor_msgs/msg/Image[gz.msgs.Image',
        ]
    bridged += [f'/joint_cmd/{j}@std_msgs/msg/Float64]gz.msgs.Double'
                for j in ARM_NECK_JOINTS]
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='ros_gz_bridge',
        output='screen', arguments=bridged, parameters=[{'use_sim_time': True}],
    )

    # Attention chime (/robot/chime from bridge_node): audible only with the GUI.
    chime = Node(package='combini_control', executable='chime_node', name='chime_node',
                 output='screen', parameters=[{'play_audio': not headless}])

    actions = [
        SetEnvironmentVariable('COMBINI_LAYOUT', layout),
        robot_state_publisher, gazebo, spawn_robot, bridge, chime, *gui_actions,
    ]
    bridge_port = LaunchConfiguration('bridge_port').perform(context).strip()
    if bridge_port:
        if not bridge_port.isdigit():
            raise RuntimeError(f"bridge_port must be a TCP port number, got '{bridge_port}'")
        # Read by combini_brain (bridge_node, evaluation_markers) as the HTTP
        # port of the bridge; empty keeps the inherited value / default 5000.
        actions.insert(0, SetEnvironmentVariable('COMBINI_BRIDGE_PORT', bridge_port))
    if range_sensors:
        actions.append(Node(
            package='combini_control', executable='range_sensors_node',
            name='range_sensors_node', output='screen',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        ))
    if perception_gt:
        # gz's boundingbox_camera ignores <gz_frame_id> and stamps boxes with
        # "combini_robot/head_link/gt_boxes"; that frame is the camera optical
        # frame (pixel coordinates), so alias it in TF.
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='perception_gt_frame', output='screen',
            arguments=['--frame-id', 'camera_optical_link',
                       '--child-frame-id', 'combini_robot/head_link/gt_boxes'],
            parameters=[{'use_sim_time': True}],
        ))
    if _as_bool(context, 'start_gesture'):
        actions.append(Node(
            package='combini_control', executable='gesture_node', name='gesture_node',
            output='screen',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        ))
    if _as_bool(context, 'start_markers'):
        actions.append(Node(
            package='combini_brain', executable='evaluation_markers',
            name='navigation_evaluation_markers', output='screen',
        ))
    return actions


def generate_launch_description():
    pkg_sim = get_package_share_directory('combini_simulation')
    bool_arg = dict(choices=['true', 'false'])
    return LaunchDescription([
        DeclareLaunchArgument(
            'world', default_value='',
            description='Explicit SDF world file (overrides layout)'),
        DeclareLaunchArgument(
            'layout', default_value='combini_store',
            description='Store layout name: uses worlds/<layout>.world'),
        DeclareLaunchArgument(
            'headless', default_value='false', **bool_arg,
            description='Run Gazebo server with off-screen camera and LiDAR rendering'),
        DeclareLaunchArgument(
            'sim_lidar', default_value='true', **bool_arg,
            description='Add the simulation-only 360° LiDAR (/scan)'),
        DeclareLaunchArgument(
            'drive', default_value='diff', choices=['diff', 'mecanum'],
            description='Gazebo base controller'),
        DeclareLaunchArgument(
            'range_sensors', default_value='true', **bool_arg,
            description='Simulate 4 ToF + 4 ultrasonic range sensors'),
        DeclareLaunchArgument(
            'perception_gt', default_value='false', **bool_arg,
            description='Ground-truth bounding-box + segmentation cameras (CPU heavy)'),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='-7.0'),
        DeclareLaunchArgument('spawn_yaw', default_value='1.5708'),
        DeclareLaunchArgument('start_gesture', default_value='true', **bool_arg),
        DeclareLaunchArgument('start_markers', default_value='true', **bool_arg),
        DeclareLaunchArgument(
            'bridge_port', default_value='',
            description='HTTP port of combini_brain bridge_node, exported as '
                        'COMBINI_BRIDGE_PORT (empty: inherit env / default 5000)'),
        OpaqueFunction(function=_acquire_simulator_lock),
        AppendEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH', value=os.path.join(pkg_sim, 'models'),
            prepend=True),
        OpaqueFunction(function=_launch_setup),
    ])
