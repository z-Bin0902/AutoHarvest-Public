"""Point-LIO localization bringup (Milestone B): drop-in replacement for
gt_localization.launch.py.

Runs: cloud_adapter + point_lio + lio_bridge + pointcloud_to_laserscan.
Produces: map->odom TF (from LIO, not ground truth) + /scan_2d (for the
Nav2 costmap obstacle layer).  The LIO TF sub-tree (lio_odom->lio_body)
stays isolated; lio_bridge bridges it into the mission tree.

Typical use (Milestone C -- coverage under LIO):

    T1: ros2 launch pkg_harvester_simulation gz_sim.launch.py \
            world:=...coverage_field.sdf rviz_config:=...coverage.rviz
    T2: ros2 launch pkg_harvester_localization lio_localization.launch.py
    T3: ros2 launch pkg_harvester_simulation nav2.launch.py
    T4: ros2 launch pkg_harvester_autonomy local_planner.launch.py

Args:
    time_mode: zero | spin   zero (default) = quantitative baseline;
                             spin = per-point-time/de-skew stress test
    eval:      ground-truth comparison node (default false; enable for
               standalone validation, NOT for mission runs)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('pkg_harvester_localization')
    pkg_sim = FindPackageShare('pkg_harvester_simulation')

    args = [
        DeclareLaunchArgument('time_mode', default_value='zero',
                              description='per-point time synthesis: zero | spin'),
        DeclareLaunchArgument('eval', default_value='false',
                              description='run the ground-truth eval node (standalone only)'),
    ]

    # ---- shared pointcloud_to_laserscan (/scan_2d for costmap + RViz) ----
    p2l = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_sim, 'launch', 'p2l.launch.py'])
        ]),
    )

    # ---- gz cloud -> Point-LIO velodyne format ----
    adapter = Node(
        package='pkg_harvester_localization', executable='cloud_adapter',
        name='cloud_adapter', output='screen',
        parameters=[{'use_sim_time': True,
                     'time_mode': ParameterValue(
                         LaunchConfiguration('time_mode'), value_type=str)}])

    # ---- Point-LIO (lio_odom -> lio_body, isolated TF) ----
    pointlio = Node(
        package='point_lio', executable='pointlio_mapping',
        name='point_lio', output='screen',
        parameters=[PathJoinSubstitution([pkg, 'config', 'pointlio_sim.yaml']),
                    {'use_sim_time': True}])

    # ---- bridge lio_odom->lio_body into map->odom ----
    bridge = Node(
        package='pkg_harvester_localization', executable='lio_bridge',
        name='lio_bridge', output='screen',
        parameters=[{'use_sim_time': True}])

    # ---- optional eval (standalone validation only) ----
    evaln = Node(
        package='pkg_harvester_localization', executable='lio_eval',
        name='lio_eval', output='screen',
        condition=IfCondition(LaunchConfiguration('eval')),
        parameters=[{'use_sim_time': True}])

    return LaunchDescription(args + [p2l, adapter, pointlio, bridge, evaln])
