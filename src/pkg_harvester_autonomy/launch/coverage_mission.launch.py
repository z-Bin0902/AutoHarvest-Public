"""Launch the segmented coverage mission (header up/down at headlands).

Prereq: gz_sim + nav2 (+ slam) already running.
    ros2 launch pkg_harvester_autonomy coverage_mission.launch.py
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
        DeclareLaunchArgument("config", default_value=default_cfg,
                              description="coverage params yaml"),
        Node(
            package="pkg_harvester_autonomy",
            executable="coverage_mission",
            name="coverage_mission",
            output="screen",
            parameters=[config],
        ),
    ])
