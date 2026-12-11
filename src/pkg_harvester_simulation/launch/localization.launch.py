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
robot_localization bring-up (Stage 4): local odom EKF, + optional GPS global.

Normally included by gz_sim.launch.py (localization:=true, the default).

Always:
  ekf_filter_node_odom   wheel odom + IMU  -> TF odom->base_footprint
                                              /odometry/filtered

Only when global_ekf:=true (Stage-4 GPS-global mode, NO SLAM):
  navsat_transform       IMU + GPS + /odometry/filtered -> /odometry/gps
  ekf_filter_node_map    wheel odom + IMU + /odometry/gps -> TF map->odom
                                              /odometry/filtered/global

IMPORTANT -- who owns map->odom:
  * Stage 5 (SLAM): slam_toolbox owns map->odom. Keep global_ekf:=false (default)
    so the global GPS EKF does NOT also publish map->odom (that would be a
    conflicting double publisher and break TF).
  * Stage 4 (GPS, no SLAM): set global_ekf:=true to get map->odom from GPS.

TF tree:
  global_ekf:=false ->            odom -> base_footprint -> ...   (SLAM adds map->odom)
  global_ekf:=true  ->  map -> odom -> base_footprint -> ...
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    ekf_yaml = PathJoinSubstitution([pkg_sim, "config", "ekf.yaml"])

    use_sim_time = LaunchConfiguration("use_sim_time")
    global_ekf = LaunchConfiguration("global_ekf")
    global_ekf_tf = LaunchConfiguration("global_ekf_tf")

    # ---- Local EKF: odom -> base_footprint (smooth, GPS-free). ALWAYS on. ----
    ekf_odom = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node_odom",
        output="screen",
        parameters=[ekf_yaml, {"use_sim_time": use_sim_time}],
        # default output topic /odometry/filtered (consumed by navsat_transform)
    )

    # ---- navsat_transform: GPS -> map-frame odometry (only if global_ekf) ----
    navsat = Node(
        package="robot_localization",
        executable="navsat_transform_node",
        name="navsat_transform",
        output="screen",
        parameters=[ekf_yaml, {"use_sim_time": use_sim_time}],
        remappings=[
            ("imu", "/imu/data"),
            ("gps/fix", "/gps/fix"),
            ("odometry/filtered", "/odometry/filtered"),   # from ekf_odom
            ("odometry/gps", "/odometry/gps"),             # -> ekf_map odom1
            ("gps/filtered", "/gps/filtered"),
        ],
        condition=IfCondition(global_ekf),
    )

    # ---- Global EKF: map -> odom (fuses GPS; only if global_ekf) ----
    ekf_map = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node_map",
        output="screen",
        # publish_tf comes from global_ekf_tf: false (default) = topic-only,
        # coexists with SLAM; true = GPS-primary, owns map->odom (no SLAM!).
        parameters=[ekf_yaml, {
            "use_sim_time": use_sim_time,
            "publish_tf": ParameterValue(global_ekf_tf, value_type=bool),
        }],
        remappings=[
            ("odometry/filtered", "/odometry/filtered/global"),
            ("accel/filtered", "/accel/filtered/global"),
        ],
        condition=IfCondition(global_ekf),
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true",
                              description="Use /clock from Gazebo"),
        DeclareLaunchArgument(
            "global_ekf_tf",
            default_value="false",
            description=(
                "Let the global GPS EKF publish map->odom in GPS-primary mode; "
                "false keeps it topic-only"
            ),
        ),
        DeclareLaunchArgument(
            "global_ekf",
            default_value="true",
            description=(
                "Run navsat_transform and the global map EKF; set false when "
                "slam_toolbox owns map->odom"
            ),
        ),
        ekf_odom,
        navsat,
        ekf_map,
    ])
