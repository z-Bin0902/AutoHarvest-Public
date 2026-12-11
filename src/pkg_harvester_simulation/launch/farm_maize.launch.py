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
Maize farm demo: harvester in the maize-field world, Gazebo GUI.

  ros2 launch pkg_harvester_simulation farm_maize.launch.py

Uses worlds/farm_maize.sdf -- real maize plants (maize_01/maize_02 meshes from
FieldRobotEvent/virtual_maize_field, CC BY-SA) in rows, Fuel trees, fence.
Thin wrapper over gz_sim.launch.py (world + gz_gui on).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("pkg_harvester_simulation")
    world = PathJoinSubstitution([pkg, "worlds", "farm_maize.sdf"])
    gz_sim = PathJoinSubstitution([pkg, "launch", "gz_sim.launch.py"])
    return LaunchDescription([
        DeclareLaunchArgument("gz_gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([gz_sim]),
            launch_arguments={
                "world": world,
                "gz_gui": LaunchConfiguration("gz_gui"),
                "rviz": LaunchConfiguration("rviz"),
            }.items(),
        ),
    ])
