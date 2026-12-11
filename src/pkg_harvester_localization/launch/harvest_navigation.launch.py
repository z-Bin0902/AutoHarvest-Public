from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    default=str(Path(get_package_share_directory('pkg_harvester_localization'))/'config/harvest_navigation.yaml')
    def start(context):
        args=['--method',LaunchConfiguration('method').perform(context),'--config',LaunchConfiguration('config').perform(context),'--output',LaunchConfiguration('output').perform(context)]
        if LaunchConfiguration('camera_color').perform(context).lower()=='true':args.append('--camera-color')
        if LaunchConfiguration('gui').perform(context).lower()=='true':args.append('--gui')
        return [Node(package='pkg_harvester_localization',executable='harvest_navigation_node',name='harvest_navigation_'+LaunchConfiguration('method').perform(context),output='screen',arguments=args)]
    return LaunchDescription([DeclareLaunchArgument('method',default_value='fused'),DeclareLaunchArgument('config',default_value=default),DeclareLaunchArgument('output'),DeclareLaunchArgument('gui',default_value='true'),DeclareLaunchArgument('camera_color',default_value='true'),OpaqueFunction(function=start)])
