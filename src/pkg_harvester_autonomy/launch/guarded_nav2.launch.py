"""Simulation-only MPPI wiring for control_validation, pending dynamics checks.

Do not combine with nav2.launch.py/nav2_coverage.launch.py or their direct relay.
This launch does not start Gazebo, localization, a mission or a physical driver.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    rewrites={
        'controller_server.ros__parameters.goal_checker.xy_goal_tolerance':'0.2',
        'controller_server.ros__parameters.goal_checker.yaw_goal_tolerance':'0.25',
        'controller_server.ros__parameters.FollowPath.vx_max':'0.5',
        'controller_server.ros__parameters.FollowPath.AckermannConstraints.min_turning_r':'6.5',
        'local_costmap.local_costmap.ros__parameters.global_frame':'map',
        'local_costmap.local_costmap.ros__parameters.robot_base_frame':'front_drive_axle',
        # Union box, including lifted feeder, expressed relative to front axle F.
        'local_costmap.local_costmap.ros__parameters.footprint':
            '[[2.85,1.76],[2.85,-1.40],[-3.90,-1.40],[-3.90,1.76]]',
    }
    params=RewrittenYaml(source_file=LaunchConfiguration('params_file'),root_key='',
                         param_rewrites=rewrites,convert_types=True)
    return LaunchDescription([
        DeclareLaunchArgument('params_file',default_value=PathJoinSubstitution([
            FindPackageShare('pkg_harvester_simulation'),'config','nav2_params.yaml'])),
        Node(package='tf2_ros',executable='static_transform_publisher',name='front_drive_axle_frame',
             arguments=['--x','1.43324116138999','--y','0','--z','0',
                        '--frame-id','base_footprint','--child-frame-id','front_drive_axle'],
             parameters=[{'use_sim_time':True}]),
        Node(package='nav2_controller',executable='controller_server',name='controller_server',
             parameters=[params,{'use_sim_time':True,
                                 'odom_topic':'/ackermann_steering_controller/odometry'}],
             remappings=[('cmd_vel','/control_validation/nav_cmd_vel')],output='screen'),
        Node(package='nav2_lifecycle_manager',executable='lifecycle_manager',name='guarded_nav2_lifecycle',
             parameters=[{'use_sim_time':True,'autostart':True,'node_names':['controller_server']}]),
    ])
