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
Farm world demo: open the harvester in the farmland world, in the Gazebo GUI.

  ros2 launch pkg_harvester_simulation farm.launch.py

A thin convenience wrapper over gz_sim.launch.py with the farm.sdf world and the
Gazebo GUI on -- so you don't have to type the long
`world:=$(ros2 pkg prefix ...)/worlds/farm.sdf gz_gui:=true` string.

Override anything via the same args, e.g.:
  ros2 launch pkg_harvester_simulation farm.launch.py rviz:=true gz_gui:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("pkg_harvester_simulation")
    farm_world = PathJoinSubstitution([pkg, "worlds", "farm_hd.sdf"])
    gz_sim = PathJoinSubstitution([pkg, "launch", "gz_sim.launch.py"])

    return LaunchDescription([
        DeclareLaunchArgument("gz_gui", default_value="true",
                              description="Open the Gazebo GUI (default true for this demo)"),
        DeclareLaunchArgument("rviz", default_value="false",
                              description="Also open RViz"),
        DeclareLaunchArgument("teleop", default_value="false",
                              description="Open xterm keyboard teleop"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([gz_sim]),
            launch_arguments={
                "world": farm_world,
                "gz_gui": LaunchConfiguration("gz_gui"),
                "rviz": LaunchConfiguration("rviz"),
                "teleop": LaunchConfiguration("teleop"),
            }.items(),
        ),
    ])
