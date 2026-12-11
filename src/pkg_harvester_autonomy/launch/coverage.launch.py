"""Launch the coverage navigator with config/coverage.yaml.

Usage:
    ros2 launch pkg_harvester_autonomy coverage.launch.py
    ros2 launch pkg_harvester_autonomy coverage.launch.py auto_start:=true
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
    auto_start = LaunchConfiguration("auto_start")

    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default_cfg,
                              description="coverage params yaml"),
        DeclareLaunchArgument("auto_start", default_value="false",
                              description="auto-send the path once Nav2 is up"),
        Node(
            package="pkg_harvester_autonomy",
            executable="coverage_navigator",
            name="coverage_navigator",
            output="screen",
            parameters=[config, {"auto_start": auto_start}],
        ),
    ])
