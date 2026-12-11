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
Run minimal Nav2 for the coverage mission.

Uses only controller_server (MPPI), its local costmap, a lifecycle manager,
and the /cmd_vel to Ackermann relay.

The coverage local_planner (pkg_harvester_autonomy) drives MPPI via the
FollowPath action directly, so planner_server / global_costmap / bt_navigator /
behavior_server / smoother / waypoint_follower are NOT used. Dropping them frees
CPU on the Jetson so slam_toolbox keeps map->odom fresh -- otherwise MPPI aborts
on "extrapolation into the future" when slam falls behind under load.

Run alongside:
    ros2 launch pkg_harvester_simulation gz_sim.launch.py world:=...coverage_field.sdf
    ros2 launch pkg_harvester_simulation slam.launch.py
    ros2 launch pkg_harvester_simulation nav2_coverage.launch.py
    ros2 launch pkg_harvester_autonomy local_planner.launch.py
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    params_file = LaunchConfiguration("params_file")
    default_params = PathJoinSubstitution([pkg_sim, "config", "nav2_params.yaml"])

    controller_server = Node(
        package="nav2_controller",
        executable="controller_server",
        name="controller_server",
        output="screen",
        parameters=[params_file, {"use_sim_time": True}],
    )
    lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_coverage",
        output="screen",
        parameters=[{
            "autostart": True,
            "node_names": ["controller_server"],
            "use_sim_time": True,
        }],
    )
    cmd_vel_relay = Node(
        package="topic_tools",
        executable="relay",
        name="nav2_cmd_vel_relay",
        output="screen",
        arguments=["/cmd_vel", "/ackermann_steering_controller/reference_unstamped"],
        parameters=[{"use_sim_time": True}],
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file", default_value=default_params,
            description="Nav2 params YAML (controller_server + local_costmap sections)"),
        controller_server,
        lifecycle_manager,
        cmd_vel_relay,
    ])
