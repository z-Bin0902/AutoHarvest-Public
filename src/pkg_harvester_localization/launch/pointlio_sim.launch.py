"""Point-LIO standalone bringup for the SIMULATION (phase 1 of the
Point-LIO + GNSS fusion workstream).

Runs: cloud_adapter (/scan/points -> /points_lio, per-point time + ring),
point_lio (odom /aft_mapped_to_init, TF lio_odom->lio_body -- separate from
the mission TF tree), lio_eval (vs /ground_truth/odom, CSV + summary), and
optionally a scripted driver / RViz.

Typical use, on the Jetson:
    T1: ros2 launch pkg_harvester_simulation gz_sim.launch.py world:=...
    T2: ros2 launch pkg_harvester_localization pointlio_sim.launch.py drive:=true
Args:
    time_mode: zero | spin   zero (default) = quantitative baseline;
                             spin = per-point-time/de-skew pipeline stress test
    drive:     true starts the scripted stadium-lap driver (no Nav2 needed)
    eval:      ground-truth comparison node (default true)
    rviz:      dedicated Point-LIO RViz window (fixed frame lio_odom)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('pkg_harvester_localization')

    args = [
        DeclareLaunchArgument('time_mode', default_value='zero',
                              description='per-point time synthesis: zero | spin'),
        DeclareLaunchArgument('drive', default_value='false',
                              description='run the scripted drive pattern'),
        DeclareLaunchArgument('eval', default_value='true',
                              description='run the ground-truth eval node'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='open a dedicated Point-LIO RViz'),
    ]

    adapter = Node(
        package='pkg_harvester_localization', executable='cloud_adapter',
        name='cloud_adapter', output='screen',
        parameters=[{'use_sim_time': True,
                     'time_mode': ParameterValue(
                         LaunchConfiguration('time_mode'), value_type=str)}])

    pointlio = Node(
        package='point_lio', executable='pointlio_mapping',
        name='point_lio', output='screen',
        parameters=[PathJoinSubstitution([pkg, 'config', 'pointlio_sim.yaml']),
                    {'use_sim_time': True}])

    evaln = Node(
        package='pkg_harvester_localization', executable='lio_eval',
        name='lio_eval', output='screen',
        condition=IfCondition(LaunchConfiguration('eval')),
        parameters=[{'use_sim_time': True}])

    drive = Node(
        package='pkg_harvester_localization', executable='drive_pattern',
        name='drive_pattern', output='screen',
        condition=IfCondition(LaunchConfiguration('drive')),
        parameters=[{'use_sim_time': True}])

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz_pointlio',
        arguments=['-d', PathJoinSubstitution([pkg, 'rviz', 'pointlio.rviz'])],
        condition=IfCondition(LaunchConfiguration('rviz')),
        parameters=[{'use_sim_time': True}])

    return LaunchDescription(args + [adapter, pointlio, evaln, drive, rviz])
