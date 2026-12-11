# -*- coding: utf-8 -*-
"""Sensor/control-subscriber-only view of CT020 images and W1G clouds.

No bag player, sensor driver, GPIO trigger, recorder, mapper or TF publisher is
started here.  The viewer inherits its launching terminal's ROS environment.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('%s must be true or false' % name)


def _require_file(value, name):
    path = Path(str(value).strip())
    if not path.is_file():
        raise ValueError('%s does not exist: %s' % (name, path))
    return str(path.resolve())


def _setup(context, *args, **kwargs):
    acknowledged = _parse_bool(
        LaunchConfiguration('acknowledge_capture_load').perform(context),
        'acknowledge_capture_load')
    if not acknowledged:
        raise RuntimeError(
            'the live viewer adds a camera and point-cloud DDS subscriber and '
            'has not yet passed formal capture load A/B testing; set '
            'acknowledge_capture_load:=true only for an intentional trial')
    share = get_package_share_directory('hikrobot_ct020_driver')
    rviz_config = _require_file(
        Path(share) / 'rviz' / 'ct020_lidar_live_view.rviz',
        'installed live RViz config')
    return [
        LogInfo(msg=(
            'WARNING - LIVE VIEW ONLY: no sensor/control publishers, raw '
            'Bayer image, '
            'no TF or '
            'calibrated overlay. Stop it if capture queue/guard/disk health '
            'changes.')),
        Node(
            package='rviz2',
            executable='rviz2',
            name='ct020_lidar_live_view',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': False}],
            output='screen',
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'acknowledge_capture_load',
            default_value='false',
            description=(
                'Explicitly acknowledge that this extra DDS subscriber is '
                'not yet qualified for formal-rate capture.')),
        OpaqueFunction(function=_setup),
    ])
