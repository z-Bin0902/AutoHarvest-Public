# -*- coding: utf-8 -*-
"""HI14 IMU 驱动启动文件。

用法：
  ros2 launch hipnuc_hi14_driver hi14_driver.launch.py
  ros2 launch hipnuc_hi14_driver hi14_driver.launch.py params_file:=/path/to/override.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('hipnuc_hi14_driver'),
        'config', 'hi14_params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='驱动参数 yaml'),
        Node(
            package='hipnuc_hi14_driver',
            executable='hi14_driver_node',
            name='hi14_imu_driver',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
        ),
    ])
