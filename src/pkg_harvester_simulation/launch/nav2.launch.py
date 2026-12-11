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
Nav2 bring-up (Stage 5) for the harvester.

Run alongside a live sim + SLAM:

    ros2 launch pkg_harvester_simulation gz_sim.launch.py world:=<field.sdf>
    ros2 launch pkg_harvester_simulation slam.launch.py
    ros2 launch pkg_harvester_simulation nav2.launch.py

Includes nav2_bringup/navigation_launch.py (controller, planner, behaviors,
bt_navigator, smoother, waypoint_follower, velocity_smoother + lifecycle
manager) with our ackermann-tuned config/nav2_params.yaml. It does NOT start
map_server or AMCL -- slam_toolbox supplies /map and the map->odom TF.

Nav2's controller publishes geometry_msgs/Twist on /cmd_vel; a topic_tools
relay forwards it to the ackermann controller's reference topic. (Send goals
from RViz "Nav2 Goal" or via the /navigate_to_pose action.)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    pkg_nav2 = FindPackageShare("nav2_bringup")

    params_file = LaunchConfiguration("params_file")
    map_yaml = LaunchConfiguration("map")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")

    default_params = PathJoinSubstitution([pkg_sim, "config", "nav2_params.yaml"])

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_nav2, "launch", "navigation_launch.py"])
        ]),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "params_file": params_file,
            "autostart": autostart,
        }.items(),
    )

    # ---- Operation mode: static map from a saved file (map:=/path/field.yaml).
    # Replaces live SLAM: map_server publishes /map (transient local) for the
    # global costmap static layer. Run gz_sim with global_ekf:=true so GPS
    # provides map->odom, and do NOT launch slam.launch.py. ----
    has_map = PythonExpression(["'", map_yaml, "' != ''"])
    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[{
            "yaml_filename": map_yaml,
            "use_sim_time": use_sim_time,
        }],
        condition=IfCondition(has_map),
    )
    map_lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_map",
        output="screen",
        parameters=[{
            "autostart": True,
            "node_names": ["map_server"],
            "use_sim_time": use_sim_time,
        }],
        condition=IfCondition(has_map),
    )

    # Nav2 /cmd_vel (Twist) -> ackermann controller reference
    cmd_vel_relay = Node(
        package="topic_tools",
        executable="relay",
        name="nav2_cmd_vel_relay",
        output="screen",
        arguments=["/cmd_vel", "/ackermann_steering_controller/reference_unstamped"],
        parameters=[{"use_sim_time": use_sim_time}],
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true",
                              description="Use /clock from Gazebo"),
        DeclareLaunchArgument("autostart", default_value="true",
                              description="Auto-activate the Nav2 lifecycle nodes"),
        DeclareLaunchArgument("params_file", default_value=default_params,
                              description="Nav2 params YAML"),
        DeclareLaunchArgument(
            "map",
            default_value="",
            description=(
                "Saved map YAML: starts map_server instead of SLAM; pair with "
                "gz_sim global_ekf:=true"
            ),
        ),
        nav2,
        map_server,
        map_lifecycle,
        cmd_vel_relay,
    ])
