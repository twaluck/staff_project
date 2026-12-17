#!/usr/bin/env python3
"""View the robot in RViz for GESTURE testing.

Unlike view_robot.launch.py, this does NOT start joint_state_publisher_gui;
instead it starts combini_control/gesture_node with publish_joint_states:=true
so the gesture node is the sole publisher of /joint_states (no simulator).
Drive it with keyboard_teleop or e.g.
  ros2 topic pub --once /arm_command std_msgs/String "data: wave_right"
  ros2 topic pub --once /neck_command std_msgs/String "data: look_at 1.0 0.5 1.0"
(combini_control is not declared as a dependency to avoid a package cycle:
its tests use this package's URDF.)
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command


def generate_launch_description():
    pkg = get_package_share_directory('combini_description')
    xacro_file = os.path.join(pkg, 'urdf', 'combini_robot.urdf.xacro')
    rviz_config = os.path.join(pkg, 'rviz', 'view_robot.rviz')

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),
        # NOTE: no joint_state_publisher_gui here on purpose.
        # gesture_node publishes /joint_states for the arms and neck.
        Node(
            package='combini_control',
            executable='gesture_node',
            output='screen',
            parameters=[{'robot_description': robot_description,
                         'publish_joint_states': True}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_config],
            output='screen',
        ),
    ])
