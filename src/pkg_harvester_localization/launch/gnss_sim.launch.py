"""Synthetic GNSS bringup (phase 2): gnss_sim (device-interface emulation
from ground truth) + gnss_to_enu (LLA->fixed-ENU pose) with the live
gt_check round-trip validation on.

    ros2 launch pkg_harvester_localization gnss_sim.launch.py
    ros2 topic echo /gnss/pose_enu          # ENU pose for the backend
    ros2 param set /gnss_sim mode float     # fault injection, see gnss_sim.py

Args: mode (fixed|float|outage), latency, baseline_yaw_in_base_deg.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('mode', default_value='fixed'),
        DeclareLaunchArgument('latency', default_value='0.05'),
        DeclareLaunchArgument('baseline_yaw_in_base_deg', default_value='-90.0'),
    ]

    sim = Node(
        package='pkg_harvester_localization', executable='gnss_sim',
        name='gnss_sim', output='screen',
        parameters=[{
            'use_sim_time': True,
            'mode': ParameterValue(LaunchConfiguration('mode'), value_type=str),
            'latency': ParameterValue(LaunchConfiguration('latency'),
                                      value_type=float),
            'baseline_yaw_in_base_deg': ParameterValue(
                LaunchConfiguration('baseline_yaw_in_base_deg'),
                value_type=float),
        }])

    to_enu = Node(
        package='pkg_harvester_localization', executable='gnss_to_enu',
        name='gnss_to_enu', output='screen',
        parameters=[{'use_sim_time': True, 'gt_check': True}])

    return LaunchDescription(args + [sim, to_enu])
