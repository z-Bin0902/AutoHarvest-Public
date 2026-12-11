"""Opt-in adapters only; no Gazebo, sensors, Nav2, training or CAN startup.

Default mock transport cannot reach existing simulator actuator topics.
Simulation needs the separate documented resource/TF/controller checks.
Main-vehicle virgin-field preflight currently rejects the task: no goal is sent.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params={'transport':LaunchConfiguration('transport'),
            'use_sim_time':LaunchConfiguration('use_sim_time')}
    return LaunchDescription([
        DeclareLaunchArgument('transport',default_value='mock',choices=['mock','simulation']),
        DeclareLaunchArgument('use_sim_time',default_value='false',choices=['false','true']),
        Node(package='pkg_harvester_autonomy',executable='simulation_command_gate',
             name='simulation_command_gate',parameters=[params],output='screen'),
        Node(package='pkg_harvester_autonomy',executable='guarded_coverage',
             name='guarded_coverage',parameters=[params],output='screen'),
    ])
