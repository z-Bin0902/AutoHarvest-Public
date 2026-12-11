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
SLAM bring-up (Stage 5): pointcloud_to_laserscan + slam_toolbox.

Run alongside a live sim (gz_sim.launch.py, localization on / global_ekf off):

    ros2 launch pkg_harvester_simulation slam.launch.py

Pipeline:
  /scan/points (3D PointCloud2 from the gpu_lidar bridge)
        -> pointcloud_to_laserscan  (flatten to 2D in base_footprint frame,
                                      height window 0.2..2.5 m)
        -> /scan_2d (sensor_msgs/LaserScan)
        -> slam_toolbox (async mapping) -> /map  +  TF map->odom

Why flatten the cloud instead of using the bridged /scan: the LiDAR sits ~3.3 m
up and spans +/-15 deg over 16 rings, so the single-ring sensor_msgs/LaserScan
from the bridge is one elevation slice that mostly hits the ground. Projecting
the 3D cloud within a height band gives a clean 2D scan of the actual obstacles.

slam_toolbox owns map->odom here; keep the global GPS EKF off (localization
global_ekf:=false, the default).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    slam_yaml = PathJoinSubstitution([pkg_sim, "config", "slam_toolbox.yaml"])
    use_sim_time = LaunchConfiguration("use_sim_time")

    # ---- 3D cloud -> 2D scan (shared params, see launch/p2l.launch.py) ----
    p2l = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_sim, "launch", "p2l.launch.py"])
        ]),
    )

    # ---- slam_toolbox (online async mapping) ----
    slam = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[slam_yaml, {"use_sim_time": use_sim_time}],
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true",
                              description="Use /clock from Gazebo"),
        p2l,
        slam,
    ])
