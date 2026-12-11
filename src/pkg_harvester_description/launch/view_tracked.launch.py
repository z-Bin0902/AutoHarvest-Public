# Copyright 2026 zbin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
View the provisional tracked harvester URDF in RViz with optional joint sliders.

Usage:
  ros2 launch pkg_harvester_description view_tracked.launch.py
  ros2 launch pkg_harvester_description view_tracked.launch.py gui:=false   # headless: joints idle at 0
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("pkg_harvester_description")

    urdf_xacro = PathJoinSubstitution([pkg_share, "urdf", "harvester_tracked.urdf"])
    rviz_config = PathJoinSubstitution([pkg_share, "rviz", "harvester.rviz"])

    # IMPORTANT: wrap Command(...) in ParameterValue(..., value_type=str).
    # Without this, ROS2's parameter system tries to auto-detect the type by
    # YAML-parsing the URDF text, which fails on the XML's quotes/colons with
    # "Couldn't parse param value as yaml".
    robot_description_content = Command([
        FindExecutable(name="xacro"), " ", urdf_xacro,
    ], on_stderr="warn")
    robot_description = {
        "robot_description": ParameterValue(robot_description_content, value_type=str),
    }

    use_gui = LaunchConfiguration("gui")

    return LaunchDescription([
        DeclareLaunchArgument(
            "gui", default_value="true",
            description="Open joint_state_publisher_gui (slider window)",
        ),

        # Broadcasts TF tree from /robot_description + /joint_states
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[robot_description],
        ),

        # With GUI: slider window for manual joint control
        Node(
            package="joint_state_publisher_gui",
            executable="joint_state_publisher_gui",
            condition=IfCondition(use_gui),
        ),
        # Without GUI: headless publisher (joints stay at 0)
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            condition=UnlessCondition(use_gui),
        ),

        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_config],
        ),
    ])
