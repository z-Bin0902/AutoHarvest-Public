"""Run component A (progress-indexed local planner) -> MPPI.
Prereq: gz_sim + slam + nav2 (controller_server with MPPI) up.
    ros2 launch pkg_harvester_autonomy local_planner.launch.py
Hold/resume:  ros2 topic pub /mission/estop std_msgs/msg/Bool "{data: true}"
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("pkg_harvester_autonomy")
    default_cfg = os.path.join(pkg, "config", "coverage.yaml")
    config = LaunchConfiguration("config")
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default_cfg),
        Node(package="pkg_harvester_autonomy", executable="local_planner",
             name="local_planner", output="screen", parameters=[config]),
    ])
