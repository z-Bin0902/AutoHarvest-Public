"""[DEPRECATED 2026-07-30] 请勿使用，改用 hardware_robin_w1g.launch.py。

本文件是 2026-07-13 的早期版本，配套的 hardware_seyond.yaml 里
scan_line/N_SCANS = 128 是错的（Robin W1G 实为 194）。
权威真机启动：launch/hardware_robin_w1g.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg_point_lio = get_package_share_directory('point_lio')
    
    # 真实硬件配置文件
    config_file = os.path.join(
        pkg_point_lio,
        'config',
        'hardware_seyond.yaml'
    )
    
    # RViz 配置（可选）
    rviz_config = os.path.join(
        pkg_point_lio,
        'rviz',
        'point_lio.rviz'
    )
    
    return LaunchDescription([
        # 是否启动 RViz
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz for visualization'
        ),
        
        # Point-LIO 节点
        Node(
            package='point_lio',
            executable='pointlio_mapping',
            name='point_lio',
            output='screen',
            parameters=[config_file],
            remappings=[
                # 如果需要 remap topic
                # ('/points_raw', '/iv_points'),
            ]
        ),
        
        # RViz2（可选）
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config],
            condition=lambda context: LaunchConfiguration('rviz').perform(context) == 'true'
        ),
    ])