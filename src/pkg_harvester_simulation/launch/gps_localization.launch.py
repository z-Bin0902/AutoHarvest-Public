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
GPS-primary localization for the coverage demo (Phase A of GPS+SLAM fusion).

DROP-IN replacement for slam.launch.py / gt_localization.launch.py, for the mode
where the GLOBAL GPS EKF owns map->odom (no SLAM, no ground-truth cheat).

It does the ONE remaining terminal-2 job that isn't already inside gz_sim:
  1. pointcloud_to_laserscan : /scan/points (3D) -> /scan_2d (2D, height-filtered)
     -- the SAME node/params as slam.launch.py / gt_localization.launch.py. Needed
        by the Nav2 costmap obstacle layer (avoidance) and the RViz Scan2D display.

map->odom is NOT published here: it comes from ekf_filter_node_map inside gz_sim,
which fuses wheel odom + IMU + GPS (via navsat_transform). That EKF only OWNS the
map->odom TF when gz_sim is started with global_ekf_tf:=true.

REQUIRED launch order (do NOT also run slam.launch.py / gt_localization.launch.py
-- they would fight ekf_map for map->odom):

    ros2 launch pkg_harvester_simulation gz_sim.launch.py \
        world:=...coverage_field.sdf rviz_config:=...coverage.rviz \
        global_ekf_tf:=true                       # <- GPS EKF owns map->odom
    ros2 launch pkg_harvester_simulation gps_localization.launch.py   # <- this file
    ros2 launch pkg_harvester_simulation nav2.launch.py
    ros2 launch pkg_harvester_autonomy local_planner.launch.py

Validate GPS accuracy against Gazebo truth (both are just topics; no TF conflict):
    ros2 run pkg_harvester_simulation nav_diag.py --ros-args -p use_sim_time:=true
    # watch map_err (|map->base - /ground_truth/odom|) and yaw_err stay bounded.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # ---- 3D cloud -> 2D scan (identical to slam.launch.py / gt_localization.launch.py) ----
    p2l = Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="pointcloud_to_laserscan",
        output="screen",
        remappings=[
            ("cloud_in", "/scan/points"),
            ("scan", "/scan_2d"),
        ],
        parameters=[{
            "target_frame": "base_footprint",
            "transform_tolerance": 0.05,
            "min_height": 1.0,
            "max_height": 2.5,
            "angle_min": -3.14159,
            "angle_max": 3.14159,
            "angle_increment": 0.006136,
            "scan_time": 0.1,
            "range_min": 0.6,
            "range_max": 30.0,
            "use_inf": True,
            "inf_epsilon": 1.0,
            "use_sim_time": True,
        }],
    )

    return LaunchDescription([p2l])
