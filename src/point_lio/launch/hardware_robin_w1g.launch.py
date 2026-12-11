from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    config_path = os.path.join(
        get_package_share_directory('point_lio'),
        'config',
        'hardware_robin_w1g.yaml'
    )

    params_arg = DeclareLaunchArgument(
        'params_file',
        default_value=config_path,
        description='Point-LIO hardware parameter YAML'
    )
    
    rviz_arg = DeclareLaunchArgument(
        'rviz',
        default_value='false',
        description='Launch RViz2 visualization'
    )
    
    point_lio_node = Node(
        package='point_lio',
        executable='pointlio_mapping',
        name='point_lio',
        output='screen',
        parameters=[LaunchConfiguration('params_file')]
    )
    
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(
            get_package_share_directory('point_lio'),
            'rviz_cfg',
            'loam_livox.rviz'
        )],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )
    
    return LaunchDescription([
        rviz_arg,
        params_arg,
        point_lio_node,
        rviz_node
    ])
