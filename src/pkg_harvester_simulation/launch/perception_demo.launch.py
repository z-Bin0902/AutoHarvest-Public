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
Perception demo: farm world + camera + RViz image/clouds.

!!! REQUIRES A DISCRETE GPU. On the Jetson (Tegra GL) the sim camera makes
Ignition /clock jump backward (TF reset storm) + no image (confirmed even for
plain RGB). Use on a desktop GPU only; on the Jetson use the REAL camera.

  ros2 launch pkg_harvester_simulation perception_demo.launch.py

Why a dedicated launch: the RGB-D camera is OFF in the normal launches (it can
crash the Ignition GUI on Jetson/Tegra GL). Here the gz GUI is OFF (the camera
sensor still renders server-side) and RViz shows /camera/image + /camera/points
+ /scan/points + /scan_2d. If the camera still fails to render on Tegra, retry
with software_render:=true (forces Mesa llvmpipe -- slow but reliable).

  ros2 launch pkg_harvester_simulation perception_demo.launch.py software_render:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("pkg_harvester_simulation")
    farm_world = PathJoinSubstitution([pkg, "worlds", "farm_hd.sdf"])
    gz_sim = PathJoinSubstitution([pkg, "launch", "gz_sim.launch.py"])
    rviz_cfg = PathJoinSubstitution([pkg, "rviz", "perception.rviz"])
    software_render = LaunchConfiguration("software_render")

    return LaunchDescription([
        DeclareLaunchArgument(
            "software_render",
            default_value="false",
            description="Force Mesa llvmpipe if the camera fails to render",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([gz_sim]),
            launch_arguments={
                "world": farm_world,
                "enable_camera": "true",
                "gz_gui": "false",          # avoid Tegra GUI crash; sensor renders server-side
                "rviz": "false",            # we start our own perception RViz below
                "software_render": software_render,
            }.items(),
        ),
        Node(
            package="rviz2", executable="rviz2", name="rviz2_perception",
            output="screen", arguments=["-d", rviz_cfg],
            parameters=[{"use_sim_time": True}],
        ),
    ])
