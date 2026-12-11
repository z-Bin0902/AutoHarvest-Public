"""Three subscriber-only mapping methods; independent names, views and outputs."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction,IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    own=Path(get_package_share_directory('pkg_harvester_localization'))
    lio=Path(get_package_share_directory('point_lio'))
    def start(context):
        base=Path(LaunchConfiguration('output').perform(context)).expanduser()
        if base.exists():raise ValueError('Use a new mapping output directory')
        actions=[]
        for method in ('direct','fused'):
            args=['--method',method,'--config',LaunchConfiguration('config').perform(context),'--output',str(base/method),'--camera-color']
            if LaunchConfiguration('gui').perform(context).lower()=='true':args.append('--gui')
            actions.append(Node(package='pkg_harvester_localization',executable='harvest_navigation_node',name='harvest_navigation_'+method,output='screen',arguments=args))
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(lio/'launch/hardware_robin_w1g.launch.py')),launch_arguments={'rviz':LaunchConfiguration('gui')}.items()))
        return actions
    return LaunchDescription([DeclareLaunchArgument('output'),DeclareLaunchArgument('config',default_value=str(own/'config/harvest_navigation.yaml')),DeclareLaunchArgument('gui',default_value='true'),OpaqueFunction(function=start)])
