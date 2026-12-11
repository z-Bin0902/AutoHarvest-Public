# -*- coding: utf-8 -*-
"""One-command entry point for fail-closed synchronized data capture."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


WORKSPACE_ROOT = '/home/router/Data/ws_AutoHar_v2.0'
CAPTURE_CONFIG = WORKSPACE_ROOT + '/scripts/sync_capture/capture.env'
DEFAULT_CAPTURE_ROOT = 'auto'
DEFAULT_SESSION_LABEL = 'capture'
DEFAULT_DURATION_S = '0'
DEFAULT_HARDWARE_READY = 'false'
DEFAULT_ALLOW_LIVE_VIEW_LOAD = 'false'
DEFAULT_DEFER_VALIDATION = 'false'
CAPTURE_DOMAIN_ID = '0'
CAPTURE_RMW = 'rmw_fastrtps_cpp'


def _backend_launch_path(name):
    share = Path(get_package_share_directory('hikrobot_ct020_driver'))
    path = share / 'launch' / name
    if not path.is_file():
        raise RuntimeError('capture backend launch is missing: %s' % path)
    return str(path.resolve())


def _backend_arguments(session_label, duration, capture_root, hardware_ready,
                       allow_live_view_load, defer_validation):
    return {
        'session_label': session_label,
        'duration': duration,
        'capture_root': capture_root,
        # The backend remains fail-closed unless the operator explicitly
        # acknowledges the physical checklist in the launch command.
        'assume_yes': hardware_ready,
        'allow_live_view_load': allow_live_view_load,
        'defer_validation': defer_validation,
    }


def generate_launch_description():
    backend = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(_backend_launch_path(
            'ct020_joint_capture.launch.py')),
        launch_arguments=_backend_arguments(
            LaunchConfiguration('session_label'),
            LaunchConfiguration('duration'),
            LaunchConfiguration('capture_root'),
            LaunchConfiguration('hardware_ready'),
            LaunchConfiguration('allow_live_view_load'),
            LaunchConfiguration('defer_validation'),
        ).items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'session_label',
            default_value=DEFAULT_SESSION_LABEL,
            description='Safe session label; a UTC prefix is automatic.'),
        DeclareLaunchArgument(
            'duration',
            default_value=DEFAULT_DURATION_S,
            description=(
                'Seconds to capture. Zero means no planned deadline; press '
                'Ctrl+C once and wait for the safe drain plus the selected '
                'validation policy.')),
        DeclareLaunchArgument(
            'capture_root',
            default_value=DEFAULT_CAPTURE_ROOT,
            description=(
                'auto requires the recording2 disk at /media/router/recording2/Lidar_Camera_Data. '
                'Missing, wrong or low-space disks fail; explicit paths must use the same disk.')),
        DeclareLaunchArgument(
            'hardware_ready',
            default_value=DEFAULT_HARDWARE_READY,
            description=(
                'Set true only after the six physical/safety checks. This '
                'does not bypass automatic preflight or validation.')),
        DeclareLaunchArgument(
            'allow_live_view_load',
            default_value=DEFAULT_ALLOW_LIVE_VIEW_LOAD,
            description=(
                'Keep false for the viewer-off baseline. Set true only while '
                'running the intentional subscriber-only live-view load test.')),
        DeclareLaunchArgument(
            'defer_validation',
            default_value=DEFAULT_DEFER_VALIDATION,
            description=(
                'Keep false for synchronous strict validation. Set true to '
                'finish the hardware-safe stop promptly and mark the session '
                'VALIDATION_PENDING for an explicit later finalize command.')),
        SetEnvironmentVariable(
            name='SYNC_CAPTURE_CONFIG', value=CAPTURE_CONFIG),
        SetEnvironmentVariable(
            name='ROS_DOMAIN_ID', value=CAPTURE_DOMAIN_ID),
        SetEnvironmentVariable(
            name='ROS_LOCALHOST_ONLY', value='0'),
        SetEnvironmentVariable(
            name='RMW_IMPLEMENTATION', value=CAPTURE_RMW),
        LogInfo(msg=(
            'AutoHar capture: explicit hardware readiness is required; '
            'automatic preflight, guard, recorder, drain and validator '
            'remain active.')),
        backend,
    ])
