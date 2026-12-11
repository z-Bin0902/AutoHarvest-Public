# -*- coding: utf-8 -*-
"""Launch the CT020 in Line0 mode together with the gated DO3 trigger."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ALLOWED_FREQUENCIES = (10, 15, 20, 30)
SUPERVISION_CONTRACT = 'child_exit_shutdown_v1'
DEFAULT_DEVICE_ID = 'Hikrobot-MV-CT020G-60GC01-MAX-DA8016226'
DEFAULT_START_ENABLED = 'false'
DEFAULT_CPU_AFFINITY = '7'
DEFAULT_ARAVIS_BUFFERS = '16'
DEFAULT_SOCKET_BUFFER_BYTES = '8388608'
DEFAULT_PACKET_SIZE = '0'
DEFAULT_MIN_PACKET_SIZE = '7000'
DEFAULT_PUBLISH_QUEUE_DEPTH = '16'
DEFAULT_PUBLISH_QUEUE_MAX_AGE_S = '0.5'
DEFAULT_PUBLISH_DRAIN_TIMEOUT_S = '3.0'


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('%s must be true or false' % name)


def _validate_supervision_contract(value):
    if value != SUPERVISION_CONTRACT:
        raise ValueError(
            'supervision_contract must be %s' % SUPERVISION_CONTRACT)
    return value


def _validate_device_id(value):
    device_id = str(value).strip()
    if not device_id:
        raise ValueError(
            'device_id must be an exact non-empty Aravis device id')
    return device_id


def _validate_cpu_affinity(value):
    try:
        cpu = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('cpu_affinity must be an integer') from exc
    available = os.cpu_count()
    if cpu < 0 or (available is not None and cpu >= available):
        raise ValueError(
            'cpu_affinity %d is outside available CPU range [0, %d]' %
            (cpu, (available or 1) - 1))
    return cpu


def _validate_publish_pipeline(n_buffers, queue_depth, max_age_s,
                               drain_timeout_s):
    n_buffers = int(n_buffers)
    queue_depth = int(queue_depth)
    max_age_s = float(max_age_s)
    drain_timeout_s = float(drain_timeout_s)
    if not 1 <= n_buffers <= 64:
        raise ValueError('n_buffers must be in [1, 64]')
    if not n_buffers <= queue_depth <= 64:
        raise ValueError(
            'publish_queue_depth must be in [n_buffers, 64]')
    if not 0.1 <= max_age_s <= 0.5:
        raise ValueError('publish_queue_max_age_s must be in [0.1, 0.5]')
    if not 0.5 <= drain_timeout_s <= 5.0:
        raise ValueError('publish_drain_timeout_s must be in [0.5, 5.0]')
    return n_buffers, queue_depth, max_age_s, drain_timeout_s


def _validate_timing(frequency, pulse_width_us, max_lateness_us,
                     exposure_time_us):
    rounded_frequency = int(round(frequency))
    if (abs(frequency - rounded_frequency) > 1e-9
            or rounded_frequency not in ALLOWED_FREQUENCIES):
        raise ValueError(
            'frequency_hz must be one of %s' % (ALLOWED_FREQUENCIES,))

    period_us = 1_000_000.0 / rounded_frequency
    if pulse_width_us < 100 or pulse_width_us >= period_us / 2.0:
        raise ValueError(
            'pulse_width_us must be >=100 and < half period (%.1fus)'
            % (period_us / 2.0))
    if max_lateness_us < 100 or max_lateness_us >= period_us / 2.0:
        raise ValueError(
            'max_lateness_us must be >=100 and < half period (%.1fus)'
            % (period_us / 2.0))
    if exposure_time_us <= 0.0:
        raise ValueError('exposure_time_us must be positive')
    if exposure_time_us + max_lateness_us >= period_us:
        raise ValueError(
            'exposure_time_us + max_lateness_us must be < period: '
            '%.1f + %d >= %.1f us'
            % (exposure_time_us, max_lateness_us, period_us))
    return float(rounded_frequency)


def _setup(context, *args, **kwargs):
    camera_params = LaunchConfiguration('camera_params').perform(context)
    trigger_params = LaunchConfiguration('trigger_params').perform(context)
    device_id = _validate_device_id(
        LaunchConfiguration('device_id').perform(context))
    camera_frame_id = LaunchConfiguration('camera_frame_id').perform(context)
    _validate_supervision_contract(
        LaunchConfiguration('supervision_contract').perform(context))
    start_enabled = _parse_bool(
        LaunchConfiguration('start_enabled').perform(context),
        'start_enabled')
    frequency = float(LaunchConfiguration('frequency_hz').perform(context))
    pulse_width = int(LaunchConfiguration('pulse_width_us').perform(context))
    max_lateness = int(
        LaunchConfiguration('max_lateness_us').perform(context))
    exposure = float(
        LaunchConfiguration('exposure_time_us').perform(context))
    gain = float(LaunchConfiguration('gain').perform(context))
    software_auto_gain = _parse_bool(
        LaunchConfiguration('software_auto_gain').perform(context),
        'software_auto_gain')
    software_auto_exposure = _parse_bool(
        LaunchConfiguration('software_auto_exposure').perform(context),
        'software_auto_exposure')
    if software_auto_exposure:
        if not software_auto_gain:
            raise ValueError('software_auto_exposure requires software_auto_gain=true')
        if not 4000.0 <= exposure <= 15000.0:
            raise ValueError('joint auto mode initial exposure must be in 4000..15000 us')
    elif software_auto_gain and abs(exposure - 4000.0) > 0.01:
        raise ValueError('software_auto_gain requires fixed 4000 us exposure')
    cpu_affinity = _validate_cpu_affinity(
        LaunchConfiguration('cpu_affinity').perform(context))
    supervisor_stop_file = LaunchConfiguration(
        'supervisor_stop_file').perform(context)
    guard_fault_file = LaunchConfiguration(
        'guard_fault_file').perform(context)
    continue_on_runtime_faults = _parse_bool(
        LaunchConfiguration('continue_on_runtime_faults').perform(context),
        'continue_on_runtime_faults')
    (n_buffers, publish_queue_depth, publish_queue_max_age_s,
     publish_drain_timeout_s) = _validate_publish_pipeline(
        LaunchConfiguration('n_buffers').perform(context),
        LaunchConfiguration('publish_queue_depth').perform(context),
        LaunchConfiguration('publish_queue_max_age_s').perform(context),
        LaunchConfiguration('publish_drain_timeout_s').perform(context))
    socket_buffer_bytes = int(
        LaunchConfiguration('socket_buffer_bytes').perform(context))
    if not 1_048_576 <= socket_buffer_bytes <= 64 * 1024 * 1024:
        raise ValueError(
            'socket_buffer_bytes must be in [1048576, 67108864]')
    packet_size = int(LaunchConfiguration('packet_size').perform(context))
    minimum_packet_size = int(
        LaunchConfiguration('minimum_packet_size').perform(context))
    if packet_size < 0:
        raise ValueError('packet_size must be >= 0 (0 means auto probe)')
    if not 1500 <= minimum_packet_size <= 8000:
        raise ValueError('minimum_packet_size must be in [1500, 8000]')
    frequency = _validate_timing(
        frequency, pulse_width, max_lateness,
        15000.0 if software_auto_exposure else exposure)

    camera = Node(
        package='hikrobot_ct020_driver',
        executable='ct020_driver_node',
        name='ct020_camera_driver',
        output='screen',
        respawn=continue_on_runtime_faults,
        respawn_delay=4.0,
        parameters=[
            camera_params,
            {
                'device_id': device_id,
                'frame_id': camera_frame_id,
                'trigger_mode': 'line0',
                'fps': frequency,
                'exposure_auto': 'off',
                'exposure_time_us': exposure,
                'gain_auto': 'off',
                'gain': gain,
                'software_auto_gain': software_auto_gain,
                'software_auto_exposure': software_auto_exposure,
                'n_buffers': n_buffers,
                'socket_buffer_bytes': socket_buffer_bytes,
                'packet_size': packet_size,
                'minimum_packet_size': minimum_packet_size,
                'publish_queue_depth': publish_queue_depth,
                'publish_queue_max_age_s': publish_queue_max_age_s,
                'publish_drain_timeout_s': publish_drain_timeout_s,
                'continue_on_runtime_faults': continue_on_runtime_faults,
            },
        ],
    )
    trigger = Node(
        package='hikrobot_ct020_trigger',
        executable='ct020_gpio_trigger_node',
        name='ct020_gpio_trigger',
        output='screen',
        parameters=[
            trigger_params,
            {
                'frequency_hz': frequency,
                'pulse_width_us': pulse_width,
                'max_lateness_us': max_lateness,
                'cpu_affinity': cpu_affinity,
                'start_enabled': start_enabled,
                'supervisor_stop_file': supervisor_stop_file,
                'guard_fault_file': guard_fault_file,
                'continue_on_runtime_faults': continue_on_runtime_faults,
            },
        ],
    )
    camera_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=camera,
            on_exit=[EmitEvent(event=Shutdown(
                reason='CT020 camera driver exited'))],
        ))
    trigger_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=trigger,
            on_exit=[EmitEvent(event=Shutdown(
                reason='CT020 GPIO trigger exited'))],
        ))
    if continue_on_runtime_faults:
        return [camera, trigger]
    return [camera_exit, trigger_exit, camera, trigger]


def generate_launch_description():
    share = get_package_share_directory('hikrobot_ct020_driver')
    trigger_share = get_package_share_directory('hikrobot_ct020_trigger')
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_params',
            default_value=os.path.join(share, 'config', 'ct020_params.yaml')),
        DeclareLaunchArgument(
            'trigger_params',
            default_value=os.path.join(
                trigger_share, 'config', 'ct020_trigger_params.yaml')),
        DeclareLaunchArgument(
            'device_id',
            default_value=DEFAULT_DEVICE_ID,
            description='Exact Aravis device id; override only for bench work'),
        DeclareLaunchArgument(
            'camera_frame_id',
            default_value='camera_optical_frame'),
        DeclareLaunchArgument(
            'supervision_contract',
            default_value=SUPERVISION_CONTRACT,
            description='Fail-closed shutdown when either child exits'),
        DeclareLaunchArgument(
            'start_enabled',
            default_value=DEFAULT_START_ENABLED,
            description=(
                'Fail-safe default keeps DO3 low; enable explicitly only after '
                'all consumers are ready')),
        DeclareLaunchArgument(
            'frequency_hz',
            default_value='10',
            description='Validated values: 10, 15, 20, or 30 Hz'),
        DeclareLaunchArgument(
            'pulse_width_us',
            default_value='1000',
            description='DO3 active pulse width in microseconds'),
        DeclareLaunchArgument(
            'max_lateness_us',
            default_value='10000',
            description='Skip a stale slot beyond this scheduling lateness'),
        DeclareLaunchArgument(
            'cpu_affinity',
            default_value=DEFAULT_CPU_AFFINITY,
            description='CPU index used by the DO3 trigger worker'),
        DeclareLaunchArgument(
            'supervisor_stop_file',
            default_value='',
            description=(
                'Optional local supervisor stop file checked before every '
                'rising edge')),
        DeclareLaunchArgument(
            'guard_fault_file',
            default_value='',
            description=(
                'Optional local guard fault file checked before every '
                'rising edge')),
        DeclareLaunchArgument(
            'continue_on_runtime_faults',
            default_value='false',
            description=(
                'Annotate runtime faults, pause/recover DO3 with camera READY, '
                'and respawn the camera driver instead of shutting down')),
        DeclareLaunchArgument(
            'n_buffers',
            default_value=DEFAULT_ARAVIS_BUFFERS,
            description='Bounded Aravis buffer pool size'),
        DeclareLaunchArgument(
            'socket_buffer_bytes',
            default_value=DEFAULT_SOCKET_BUFFER_BYTES,
            description='Aravis fixed GvStream receive-buffer request'),
        DeclareLaunchArgument(
            'packet_size',
            default_value=DEFAULT_PACKET_SIZE,
            description='GVSP packet size; 0 probes the end-to-end maximum'),
        DeclareLaunchArgument(
            'minimum_packet_size',
            default_value=DEFAULT_MIN_PACKET_SIZE,
            description='Minimum accepted GVSP packet-size readback'),
        DeclareLaunchArgument(
            'publish_queue_depth',
            default_value=DEFAULT_PUBLISH_QUEUE_DEPTH,
            description='Non-overwriting Image/CameraInfo application queue'),
        DeclareLaunchArgument(
            'publish_queue_max_age_s',
            default_value=DEFAULT_PUBLISH_QUEUE_MAX_AGE_S,
            description='Hard maximum age of an unpublished image pair'),
        DeclareLaunchArgument(
            'publish_drain_timeout_s',
            default_value=DEFAULT_PUBLISH_DRAIN_TIMEOUT_S,
            description='Bounded publisher-worker drain timeout'),
        DeclareLaunchArgument(
            'exposure_time_us',
            default_value='4000',
            description='Initial/fixed exposure; maximum must fit the trigger period'),
        DeclareLaunchArgument(
            'gain',
            default_value='6.0'),
        DeclareLaunchArgument(
            'software_auto_gain', default_value='false',
            description='Opt-in software brightness control'),
        DeclareLaunchArgument(
            'software_auto_exposure', default_value='false',
            description='Add bounded 4000..15000 us exposure control to auto gain'),
        OpaqueFunction(function=_setup),
    ])
