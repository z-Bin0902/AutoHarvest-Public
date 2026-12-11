from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default = str(Path(get_package_share_directory('pkg_harvester_localization'))/'config/harvest_mapping.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default),
        DeclareLaunchArgument('output', description='New output directory; existing directories are rejected'),
        Node(package='pkg_harvester_localization', executable='harvest_map_live', name='harvest_mapping',
             output='screen', parameters=[{'config': LaunchConfiguration('config'), 'output': LaunchConfiguration('output')}]),
    ])
