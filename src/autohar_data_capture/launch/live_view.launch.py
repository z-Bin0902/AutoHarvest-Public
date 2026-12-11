# -*- coding: utf-8 -*-
"""One-command subscriber-only live LiDAR and raw-camera viewer."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


LIVE_DOMAIN_ID = '0'
LIVE_RMW = 'rmw_fastrtps_cpp'
DEFAULT_ACKNOWLEDGE_CAPTURE_LOAD = 'false'


def _backend_arguments(acknowledge_capture_load):
    return {'acknowledge_capture_load': acknowledge_capture_load}


def _setup(context, *args, **kwargs):
    del context, args, kwargs
    if not os.environ.get('DISPLAY'):
        raise RuntimeError(
            'live view requires a desktop DISPLAY; use the Jetson desktop')
    share = Path(get_package_share_directory('hikrobot_ct020_driver'))
    backend = share / 'launch' / 'ct020_lidar_live_view.launch.py'
    if not backend.is_file():
        raise RuntimeError('live-view backend is missing: %s' % backend)
    return [
        LogInfo(msg=(
            'AutoHar live view: raw Bayer image plus LiDAR only; no TF or '
            'calibrated projection.')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(backend.resolve())),
            launch_arguments=_backend_arguments(
                LaunchConfiguration('acknowledge_capture_load')).items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'acknowledge_capture_load',
            default_value=DEFAULT_ACKNOWLEDGE_CAPTURE_LOAD,
            description=(
                'Set true only for an accepted viewer-load experiment. '
                'The viewer remains separate from capture.')),
        SetEnvironmentVariable(
            name='ROS_DOMAIN_ID', value=LIVE_DOMAIN_ID),
        SetEnvironmentVariable(
            name='ROS_LOCALHOST_ONLY', value='0'),
        SetEnvironmentVariable(
            name='RMW_IMPLEMENTATION', value=LIVE_RMW),
        OpaqueFunction(function=_setup),
    ])
