# -*- coding: utf-8 -*-
"""IMU 状态可视化（RViz）一键启动。

用法：
  ros2 launch hipnuc_hi14_driver hi14_rviz.launch.py
  # 驱动已在别处运行时（避免抢串口）：
  ros2 launch hipnuc_hi14_driver hi14_rviz.launch.py start_driver:=false

看什么：
  - TF 轴 world→imu_link 随 IMU 转动（转动 IMU 验证姿态跟随）
  - Imu 显示（rviz_imu_plugin）：姿态盒子 + 加速度矢量（静止≈竖直 9.8）
    需要：sudo apt install ros-humble-rviz-imu-plugin（缺了也能看 TF 轴）
默认参数使用system_time软件相对时间；RViz只检查姿态/数据，不给出同步结论。
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('hipnuc_hi14_driver')
    default_params = os.path.join(share, 'config', 'hi14_params.yaml')
    rviz_cfg = os.path.join(share, 'rviz', 'hi14_imu.rviz')
    return LaunchDescription([
        DeclareLaunchArgument('start_driver', default_value='true',
                              description='false=复用已运行的驱动（避免抢串口）'),
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='驱动参数 yaml'),
        Node(
            package='hipnuc_hi14_driver',
            executable='hi14_driver_node',
            name='hi14_imu_driver',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
            condition=IfCondition(LaunchConfiguration('start_driver')),
        ),
        Node(
            package='hipnuc_hi14_driver',
            executable='imu_tf_broadcaster',
            name='imu_tf_broadcaster',
            output='screen',
            parameters=[{'imu_topic': '/imu/data',
                         'parent_frame': 'world',
                         'max_rate_hz': 50.0}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_cfg],
        ),
    ])
