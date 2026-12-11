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
Shared pointcloud_to_laserscan node (3D cloud -> 2D scan).

Single source of truth for the laserscan parameters (height band, range,
angle resolution).  Included by slam.launch.py, gt_localization.launch.py,
and lio_localization.launch.py so the Nav2 costmap obstacle layer and RViz
Scan2D display always get a consistent /scan_2d.

  /scan/points (3D PointCloud2 from the gz gpu_lidar bridge)
      -> pointcloud_to_laserscan (flatten, height window 1.0..2.5 m)
      -> /scan_2d (sensor_msgs/LaserScan)

Height window rationale (min_height 1.0, was 0.2): the chassis pitches 1-3
deg under accel/braking and the EKF is two_d_mode, so ground returns from
the -15 deg beams re-project to z ~0.3-0.4 m in base_footprint and leaked
through a 0.2 m floor as phantom obstacle arcs.  1.0 tolerates ~4.5 deg
pitch; fence(2m)/bales(1.5m)/poles(3m) all remain inside [1.0, 2.5].

range_max 30 (was 60): height-filter error grows as range*sin(pitch) -- at
60-100 m a mere 2 deg of chassis pitch lifts OUTSIDE-FENCE ground returns
2-3.4 m, straight through the height band -> phantom walls that wobble
with every pitch event.  30 m still sees the fence everywhere it matters.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan',
            output='screen',
            remappings=[
                ('cloud_in', '/scan/points'),
                ('scan', '/scan_2d'),
            ],
            parameters=[{
                'target_frame': 'base_footprint',
                'transform_tolerance': 0.05,
                'min_height': 1.0,
                'max_height': 2.5,
                'angle_min': -3.14159,
                'angle_max': 3.14159,
                'angle_increment': 0.006136,   # 2*pi / 1024 samples
                'scan_time': 0.1,
                'range_min': 0.6,
                'range_max': 30.0,
                'use_inf': True,
                'inf_epsilon': 1.0,
                'use_sim_time': True,
            }],
        ),
    ])
