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

r"""
Spawn the harvester into Gazebo Sim with map tiles in RViz.

Uses OpenStreetMap satellite/street tiles via rviz_satellite.

Usage:
  ros2 launch pkg_harvester_simulation gz_sim_satellite.launch.py

Differences from gz_sim.launch.py:
  - Loads satellite.rviz (adds rviz_satellite/AerialMap display).
  - Publishes static map -> odom -> base_footprint TF so AerialMap has a
    fixed 'map' frame to render tiles into (until an EKF takes over).

Prerequisite (install once):
  cd <ws>/src
  git clone https://github.com/nobleo/rviz_satellite.git
  cd <ws>
  rosdep install --from-paths src --ignore-src -r -y
  colcon build --symlink-install --packages-up-to rviz_satellite \\
                                                  pkg_harvester_simulation
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    pkg_ros_gz_sim = FindPackageShare("ros_gz_sim")

    urdf_xacro = PathJoinSubstitution([pkg_sim, "urdf", "harvester_gz.urdf.xacro"])
    default_world = PathJoinSubstitution([pkg_sim, "worlds", "empty.sdf"])
    bridge_yaml = PathJoinSubstitution([pkg_sim, "config", "bridge.yaml"])
    rviz_config = PathJoinSubstitution([pkg_sim, "rviz", "satellite.rviz"])

    world = LaunchConfiguration("world")
    entity_name = LaunchConfiguration("entity_name")
    x = LaunchConfiguration("x")
    y = LaunchConfiguration("y")
    z = LaunchConfiguration("z")
    enable_camera = LaunchConfiguration("enable_camera")
    gz_gui = LaunchConfiguration("gz_gui")

    desc_share = get_package_share_directory("pkg_harvester_description")
    resource_dir = os.path.dirname(desc_share)

    robot_description = {
        "robot_description": ParameterValue(
            Command([
                FindExecutable(name="xacro"), " ", urdf_xacro,
                " enable_camera:=", enable_camera,
                " enable_control:=false",   # no ros2_control here: keep gz JSP + static odom TF
            ], on_stderr="warn"),
            value_type=str,
        ),
        "use_sim_time": True,
    }

    # ---- Gazebo headless by default ----
    gz_args_value = [
        world, " -r -v 3",
        PythonExpression(["'' if '", gz_gui, "' == 'true' else ' -s'"]),
    ]
    gz_sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_ros_gz_sim, "launch", "gz_sim.launch.py"])
        ]),
        launch_arguments=[("gz_args", gz_args_value)],
    )

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[robot_description],
    )

    spawn_node = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "/robot_description",
            "-name", entity_name,
            "-x", x, "-y", y, "-z", z,
        ],
    )
    spawn_after_gz = RegisterEventHandler(
        OnProcessStart(
            target_action=rsp_node,
            on_start=[TimerAction(period=3.0, actions=[spawn_node])],
        )
    )

    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_bridge",
        output="screen",
        parameters=[{
            "config_file": ParameterValue(bridge_yaml, value_type=str),
            "use_sim_time": True,
        }],
    )

    # ---- Static TF: map -> odom -> base_footprint ----
    # Placeholders until robot_localization (EKF) drives odom.
    map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_to_odom_static",
        arguments=["--x", "0", "--y", "0", "--z", "0",
                   "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "map", "--child-frame-id", "odom"],
    )
    odom_to_base = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="odom_to_base_static",
        arguments=["--x", "0", "--y", "0", "--z", "0",
                   "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "odom", "--child-frame-id", "base_footprint"],
    )

    # ---- RViz2 ----
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription([
        DeclareLaunchArgument("world", default_value=default_world),
        DeclareLaunchArgument("entity_name", default_value="harvester"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("z", default_value="0.1"),
        DeclareLaunchArgument("enable_camera", default_value="false",
                              description="Enable RGB-D camera (off by default on Jetson)"),
        DeclareLaunchArgument("gz_gui", default_value="false",
                              description="Open Ignition Gazebo GUI. Default false (headless)."),

        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_dir),
        AppendEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_dir),

        gz_sim_launch,
        rsp_node,
        spawn_after_gz,
        bridge_node,
        map_to_odom,
        odom_to_base,
        rviz_node,
    ])
