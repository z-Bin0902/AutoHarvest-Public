"""Run the mission behavior tree (py_trees). Prereq: gz_sim + slam + nav2 up.

    ros2 launch pkg_harvester_autonomy coverage_bt.launch.py
View the tree live:  py-trees-tree-watcher   (or watch the terminal unicode dump)
Test guards:         ros2 topic pub /mission/estop std_msgs/msg/Bool "{data: true}"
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
                              description="optional params yaml (coverage_bt namespace)"),
        Node(
            package="pkg_harvester_autonomy",
            executable="coverage_bt",
            name="coverage_bt",
            output="screen",
            parameters=[config],
        ),
    ])
