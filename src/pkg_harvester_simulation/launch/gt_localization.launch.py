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
Ground-truth "perfect SLAM" localization for the coverage demo.

DROP-IN replacement for slam.launch.py. It does the SAME two jobs slam.launch.py
did, minus the drifting SLAM:
  1. pointcloud_to_laserscan : /scan/points (3D) -> /scan_2d (2D, height-filtered)
     -- the SAME node/params as slam.launch.py. Needed by the Nav2 costmap
        obstacle layer (avoidance) and the RViz Scan2D display.
  2. gt_localization         : map->odom from /ground_truth/odom so map->base ==
        Gazebo truth (drift-free). ekf_filter_node_odom still owns odom->base.

Open-field LiDAR-SLAM drift is a separate workstream (GPS+SLAM fusion to follow).

Run it where you would have run slam.launch.py:
    ros2 launch pkg_harvester_simulation gz_sim.launch.py \
        world:=...coverage_field.sdf rviz_config:=...coverage.rviz
    ros2 launch pkg_harvester_simulation gt_localization.launch.py   # <- instead of slam.launch.py
    ros2 launch pkg_harvester_simulation nav2.launch.py
    ros2 launch pkg_harvester_autonomy local_planner.launch.py
"""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")

    # ---- 3D cloud -> 2D scan (shared params, see launch/p2l.launch.py) ----
    p2l = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_sim, "launch", "p2l.launch.py"])
        ]),
    )

    # ---- ground-truth map->odom (perfect-SLAM substitute) ----
    gt = Node(
        package="pkg_harvester_simulation",
        executable="gt_localization.py",
        name="gt_localization",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription([p2l, gt])
