"""Run store navigation with live SLAM or localization on a saved map."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(package, filename, *, condition=None, **arguments):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare(package), "launch", filename,
        ])),
        condition=condition, launch_arguments=arguments.items(),
    )


def generate_launch_description():
    store = FindPackageShare("combini_navigation")
    mapping = LaunchConfiguration("mapping")
    params = PathJoinSubstitution([store, "config", "nav2.yaml"])
    slam = include(
        "slam_toolbox", "online_async_launch.py", use_sim_time="true",
        condition=IfCondition(mapping), slam_params_file=PathJoinSubstitution([store, "config", "slam.yaml"]),
    )
    localization = include(
        "nav2_bringup", "localization_launch.py", use_sim_time="true",
        condition=UnlessCondition(mapping), params_file=params, map=LaunchConfiguration("map"),
    )
    simulation = include(
        "combini_simulation", "gazebo.launch.py", headless=LaunchConfiguration("headless"),
        condition=IfCondition(LaunchConfiguration("start_simulator")),
    )
    return LaunchDescription([
        DeclareLaunchArgument("mapping", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("map", default_value=PathJoinSubstitution([store, "maps", "store.yaml"])),
        DeclareLaunchArgument("start_simulator", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("headless", default_value="false", choices=["true", "false"]),
        simulation,
        Node(package="combini_brain", executable="odom_tf_bridge",
             parameters=[{"use_sim_time": True}], output="screen"),
        Node(package="tf2_ros", executable="static_transform_publisher", name="gazebo_laser_frame",
             arguments=["--frame-id", "sim_lidar_link", "--child-frame-id",
                        "combini_robot/base_footprint/sim_lidar"]),
        Node(package="combini_navigation", executable="gazebo_scan_filter.py", output="screen"),
        slam,
        localization,
        include("nav2_bringup", "navigation_launch.py", use_sim_time="true", params_file=params),
    ])
