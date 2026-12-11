# -*- coding: utf-8 -*-
"""Read-only LiDAR + CT020 rosbag replay and visualization.

This launch starts only rosbag playback, Bayer debayering, RViz and an
optional rqt image window. It never starts a sensor driver or GPIO process.
"""

import fcntl
import math
import os
from pathlib import Path
import stat
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


DEFAULT_SESSION_DIR = (
    '/home/router/Data/ws_AutoHar_v2.0/data/sync_capture/'
    '20260810T082454Z_first_60s_pubqueue')
DEFAULT_BAG_PATH = os.path.join(DEFAULT_SESSION_DIR, 'rosbag2')
DEFAULT_DOMAIN_ID = '88'
DEFAULT_RATE = '0.5'
DEFAULT_START_OFFSET_S = '13.0'
ACCEPTED_MARKERS = ('VALIDATED', 'VALIDATED_WITH_GAPS')
PENDING_MARKER = 'VALIDATION_PENDING'
DEFAULT_VIEW_START_DELAY_S = '2.0'
REPLAY_TOPICS = (
    '/iv_points',
    '/camera/image_raw',
    '/camera/camera_info',
    '/camera/trigger_event',
    '/camera/frame_trigger_association',
    '/imu/data',
    '/gnss/rmc',
    '/gnss/nav',
    '/gnss/nav/raw',
)
VIEW_MODES = ('joint', 'lidar', 'camera', 'gnss')
REPLAY_TOPICS_BY_VIEW_MODE = {
    'joint': REPLAY_TOPICS,
    'lidar': ('/iv_points',),
    'camera': ('/camera/image_raw', '/camera/camera_info'),
    'gnss': ('/gnss/nav',),
}
_REPLAY_LOCK_HANDLES = []
DOMAIN_DISCOVERY_TIMEOUT_S = 10.0


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('%s must be true or false' % name)


def _validate_float(value, name, minimum, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('%s must be numeric' % name) from exc
    if (not math.isfinite(parsed) or parsed < minimum or
            (maximum is not None and parsed > maximum)):
        if maximum is None:
            raise ValueError(
                '%s must be finite and at least %s' % (name, minimum))
        raise ValueError(
            '%s must be in [%s, %s]' % (name, minimum, maximum))
    return parsed


def _validate_rate(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('rate must be a finite positive number') from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError('rate must be a finite positive number')
    return parsed


def _validate_domain_id(value):
    try:
        domain_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('domain_id must be an integer') from exc
    if not 0 <= domain_id <= 232:
        raise ValueError('domain_id must be in [0, 232]')
    return domain_id


def _validate_view_mode(value):
    view_mode = str(value).strip().lower()
    if view_mode not in VIEW_MODES:
        raise ValueError(
            'view_mode must be one of: %s' % ', '.join(VIEW_MODES))
    return view_mode


def _validate_integer(value, name, minimum, maximum):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('%s must be an integer' % name) from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(
            '%s must be in [%s, %s]' % (name, minimum, maximum))
    return parsed


def _validate_loop_support(view_mode, loop):
    if view_mode == 'gnss' and loop:
        raise ValueError(
            'loop=true is not supported for view_mode=gnss because the '
            'GNSS track state does not reset across rosbag timestamp rewind')


def _resolve_bag_path(value, require_validated=True):
    raw = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if not raw:
        raise ValueError('bag_path must not be empty')

    candidate = Path(raw)
    if (candidate / 'metadata.yaml').is_file():
        bag_path = candidate
    elif (candidate / 'rosbag2' / 'metadata.yaml').is_file():
        bag_path = candidate / 'rosbag2'
    else:
        raise ValueError(
            'bag_path must be a rosbag2 directory (metadata.yaml missing): '
            '%s' % candidate)

    if not any(bag_path.glob('*.db3')):
        raise ValueError(
            'bag_path contains no sqlite3 .db3 file: %s' % bag_path)

    session_dir = bag_path.parent
    if os.path.lexists(str(session_dir / PENDING_MARKER)):
        raise ValueError(
            'session validation is still pending and cannot be replayed: %s' %
            session_dir)
    if require_validated:
        markers = [name for name in ACCEPTED_MARKERS
                   if (session_dir / name).is_file()]
        if len(markers) != 1:
            raise ValueError(
                'session must have exactly one validated marker: %s' %
                session_dir)
        conflicting = [
            name for name in (
                *ACCEPTED_MARKERS, 'INVALID', 'ABORTED', PENDING_MARKER)
            if name != markers[0]
            if (session_dir / name).exists()
        ]
        if conflicting:
            raise ValueError(
                'session has conflicting state marker(s): %s' %
                ', '.join(conflicting))
    return str(bag_path.resolve())


def _require_file(value, name):
    path = Path(os.path.expandvars(os.path.expanduser(str(value).strip())))
    if not path.is_file():
        raise ValueError('%s does not exist: %s' % (name, path))
    return str(path.resolve())


def _build_bag_command(
        bag_path, qos_path, rate, start_offset_s, loop,
        view_mode='joint'):
    view_mode = _validate_view_mode(view_mode)
    rate = _validate_rate(rate)
    command = [
        'ros2', 'bag', 'play', bag_path,
        '--clock',
        '--rate', str(rate),
        '--start-offset', str(start_offset_s),
        '--qos-profile-overrides-path', qos_path,
    ]
    if loop:
        command.append('--loop')
    command.extend([
        '--topics', *REPLAY_TOPICS_BY_VIEW_MODE[view_mode]])
    return command


def _on_player_exit(event, context):
    if getattr(context, 'is_shutdown', False):
        return []
    return_code = event.returncode
    if return_code != 0:
        raise RuntimeError(
            'ros2 bag play exited with code %s' % return_code)
    return [EmitEvent(event=Shutdown(reason='rosbag replay finished'))]


def _on_rviz_exit(event, context):
    if getattr(context, 'is_shutdown', False):
        return []
    if event.returncode != 0:
        raise RuntimeError(
            'RViz replay viewer exited with code %s' % event.returncode)
    return [EmitEvent(event=Shutdown(reason='RViz replay viewer closed'))]


def _on_image_proc_exit(event, context):
    if getattr(context, 'is_shutdown', False):
        return []
    raise RuntimeError(
        'replay image processing exited unexpectedly with code %s' %
        event.returncode)


def _on_gnss_visualizer_exit(event, context):
    if getattr(context, 'is_shutdown', False):
        return []
    raise RuntimeError(
        'GNSS replay visualizer exited unexpectedly with code %s' %
        event.returncode)


def _on_rqt_exit(event, context):
    if getattr(context, 'is_shutdown', False):
        return []
    if event.returncode != 0:
        raise RuntimeError(
            'rqt replay viewer exited with code %s' % event.returncode)
    return [EmitEvent(event=Shutdown(reason='rqt replay viewer closed'))]


def _acquire_replay_lock(domain_id, lock_root=None):
    lock_dir = (Path(lock_root) if lock_root is not None else
                Path('/tmp') / ('autohar_replay_%d' % os.getuid()))
    try:
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        directory_stat = lock_dir.lstat()
    except OSError as exc:
        raise RuntimeError(
            'cannot prepare replay lock directory: %s' % lock_dir) from exc
    if (lock_dir.is_symlink() or not stat.S_ISDIR(directory_stat.st_mode) or
            directory_stat.st_uid != os.getuid() or
            stat.S_IMODE(directory_stat.st_mode) != 0o700):
        raise RuntimeError('replay lock directory is unsafe: %s' % lock_dir)

    lock_path = lock_dir / ('domain_%d.lock' % domain_id)
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(str(lock_path), flags, 0o600)
        lock_stat = os.fstat(descriptor)
        if (not stat.S_ISREG(lock_stat.st_mode) or
                lock_stat.st_uid != os.getuid()):
            raise RuntimeError('replay lock file is unsafe: %s' % lock_path)
        handle = os.fdopen(descriptor, 'r+')
        descriptor = None
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError as exc:
        if 'handle' in locals():
            handle.close()
        raise RuntimeError(
            'another replay already owns ROS domain %d' % domain_id) from exc
    except (OSError, RuntimeError):
        if 'handle' in locals():
            handle.close()
        elif 'descriptor' in locals() and descriptor is not None:
            os.close(descriptor)
        raise


def _assert_replay_domain_idle(context, domain_id):
    environment = dict(os.environ)
    environment.update(dict(context.environment))
    command = [
        'ros2', 'node', 'list', '--no-daemon', '--spin-time', '1.0']
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            shell=False,
            timeout=DOMAIN_DISCOVERY_TIMEOUT_S,
            env=environment,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            'cannot verify replay ROS domain %d is idle: ROS/DDS discovery '
            'timed out after %.0f seconds; no playback was started. Check '
            'ROS node creation / Fast DDS runtime state before retrying.' %
            (domain_id, DOMAIN_DISCOVERY_TIMEOUT_S)) from exc
    except OSError as exc:
        raise RuntimeError(
            'cannot verify replay ROS domain %d is idle: cannot execute '
            'ros2 node list: %s' % (domain_id, exc)) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            'replay ROS domain check failed for %d: %s' %
            (domain_id, detail or 'no diagnostic'))
    nodes = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if nodes:
        raise RuntimeError(
            'replay ROS domain %d is already in use: %s. Stop the existing '
            'replay/viewer/bridge first (Ctrl+C in its owning terminal); '
            'no second player was started.' %
            (domain_id, ', '.join(nodes[:10])))


def _setup(context, *args, **kwargs):
    require_validated = _parse_bool(
        LaunchConfiguration('require_validated').perform(context),
        'require_validated')
    bag_path = _resolve_bag_path(
        LaunchConfiguration('bag_path').perform(context),
        require_validated=require_validated)
    qos_path = _require_file(
        LaunchConfiguration('qos_overrides').perform(context),
        'qos_overrides')
    show_rviz = _parse_bool(
        LaunchConfiguration('show_rviz').perform(context), 'show_rviz')
    show_rqt = _parse_bool(
        LaunchConfiguration('show_rqt').perform(context), 'show_rqt')
    view_mode = _validate_view_mode(
        LaunchConfiguration('view_mode').perform(context))
    if view_mode == 'camera':
        show_rqt = show_rqt or show_rviz
        show_rviz = False
    if show_rqt and view_mode not in ('joint', 'camera'):
        raise ValueError('show_rqt requires view_mode=joint or camera')
    loop = _parse_bool(
        LaunchConfiguration('loop').perform(context), 'loop')
    _validate_loop_support(view_mode, loop)
    rate = _validate_rate(LaunchConfiguration('rate').perform(context))
    start_offset_s = _validate_float(
        LaunchConfiguration('start_offset_s').perform(context),
        'start_offset_s', 0.0, None)
    view_start_delay_s = _validate_float(
        LaunchConfiguration('view_start_delay_s').perform(context),
        'view_start_delay_s', 0.5, 10.0)
    domain_id = _validate_domain_id(
        LaunchConfiguration('domain_id').perform(context))
    gnss_max_path_points = None
    if view_mode == 'gnss':
        gnss_max_path_points = _validate_integer(
            LaunchConfiguration('gnss_max_path_points').perform(context),
            'gnss_max_path_points', 2, 100000)

    rviz_config = None
    if show_rviz:
        rviz_argument = {
            'joint': 'rviz_config',
            'lidar': 'lidar_rviz_config',
            'gnss': 'gnss_rviz_config',
        }[view_mode]
        rviz_config = _require_file(
            LaunchConfiguration(rviz_argument).perform(context),
            rviz_argument)

    replay_lock = _acquire_replay_lock(domain_id)
    try:
        _assert_replay_domain_idle(context, domain_id)
    except Exception:
        replay_lock.close()
        raise
    _REPLAY_LOCK_HANDLES.append(replay_lock)

    player = ExecuteProcess(
        cmd=_build_bag_command(
            bag_path, qos_path, rate, start_offset_s, loop, view_mode),
        output='screen',
        emulate_tty=True,
    )
    player_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=player,
            on_exit=_on_player_exit,
        ))

    actions = [player_exit]
    if (view_mode == 'camera' or
            (view_mode == 'joint' and (show_rviz or show_rqt))):
        image_proc = ComposableNodeContainer(
            name='ct020_replay_image_proc',
            namespace='camera',
            package='rclcpp_components',
            executable='component_container',
            composable_node_descriptions=[ComposableNode(
                package='image_proc',
                plugin='image_proc::DebayerNode',
                name='debayer',
                namespace='camera',
                parameters=[{'use_sim_time': True}],
            )],
            output='screen',
        )
        actions.append(RegisterEventHandler(
            OnProcessExit(
                target_action=image_proc,
                on_exit=_on_image_proc_exit,
            )))
        actions.append(image_proc)

    if view_mode == 'gnss':
        gnss_visualizer = Node(
            package='autohar_gnss_nav_visualizer',
            executable='gnss_nav_visualizer',
            name='gnss_nav_visualizer',
            parameters=[{
                'use_sim_time': True,
                'max_path_points': gnss_max_path_points,
            }],
            output='screen',
        )
        actions.append(RegisterEventHandler(
            OnProcessExit(
                target_action=gnss_visualizer,
                on_exit=_on_gnss_visualizer_exit,
            )))
        actions.append(gnss_visualizer)

    if show_rviz:
        rviz = Node(
            package='rviz2',
            executable='rviz2',
            name='ct020_lidar_replay_rviz',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': True}],
            output='screen',
        )
        actions.append(RegisterEventHandler(
            OnProcessExit(
                target_action=rviz,
                on_exit=_on_rviz_exit,
            )))
        actions.append(rviz)

    if show_rqt:
        rqt = Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            name='ct020_replay_image_view',
            arguments=['/camera/image_color'],
            parameters=[{'use_sim_time': True}],
            output='screen',
        )
        actions.append(RegisterEventHandler(
            OnProcessExit(
                target_action=rqt,
                on_exit=_on_rqt_exit,
            )))
        actions.append(rqt)

    actions.append(TimerAction(
        period=view_start_delay_s,
        actions=[player],
    ))
    return actions


def generate_launch_description():
    share = get_package_share_directory('hikrobot_ct020_driver')
    return LaunchDescription([
        DeclareLaunchArgument(
            'bag_path',
            default_value=DEFAULT_BAG_PATH,
            description=(
                'Session directory or rosbag2 directory. The default is the '
                '2026-08-10 10 Hz VALIDATED session.')),
        DeclareLaunchArgument(
            'require_validated',
            default_value='true',
            description=(
                'Reject sessions without a clean VALIDATED marker; set false '
                'only for explicit failure diagnosis.')),
        DeclareLaunchArgument(
            'rate',
            default_value=DEFAULT_RATE,
            description=(
                'Finite positive playback multiplier, including 5.0; actual '
                'throughput is limited by storage and visualization.')),
        DeclareLaunchArgument(
            'start_offset_s',
            default_value=DEFAULT_START_OFFSET_S,
            description='Skip the capture setup pre-roll in seconds.'),
        DeclareLaunchArgument(
            'loop',
            default_value='false',
            description='Repeat playback until the launch is stopped.'),
        DeclareLaunchArgument(
            'show_rviz',
            default_value='true'),
        DeclareLaunchArgument(
            'show_rqt',
            default_value='true'),
        DeclareLaunchArgument(
            'view_mode',
            default_value='joint',
            description=(
                'joint replays the existing full preview set; lidar replays '
                'only /iv_points; camera replays only image_raw and '
                'camera_info with debayering; gnss replays only /gnss/nav.')),
        DeclareLaunchArgument(
            'gnss_max_path_points',
            default_value='5000',
            description='Bounded GNSS path history in [2, 100000].'),
        DeclareLaunchArgument(
            'view_start_delay_s',
            default_value=DEFAULT_VIEW_START_DELAY_S,
            description='Allow GUI subscribers to start before bag playback.'),
        DeclareLaunchArgument(
            'domain_id',
            default_value=DEFAULT_DOMAIN_ID,
            description=(
                'Replay-only local ROS domain; do not share it with live '
                'processes on this host.')),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=os.path.join(
                share, 'rviz', 'ct020_lidar_replay.rviz')),
        DeclareLaunchArgument(
            'lidar_rviz_config',
            default_value=os.path.join(
                share, 'rviz', 'ct020_lidar_only_replay.rviz')),
        DeclareLaunchArgument(
            'gnss_rviz_config',
            default_value=os.path.join(
                share, 'rviz', 'gnss_nav_replay.rviz')),
        DeclareLaunchArgument(
            'qos_overrides',
            default_value=os.path.join(
                share, 'config', 'ct020_lidar_replay_qos.yaml')),
        SetEnvironmentVariable(
            name='RMW_IMPLEMENTATION', value='rmw_fastrtps_cpp'),
        SetEnvironmentVariable(
            name='ROS_LOCALHOST_ONLY', value='1'),
        SetEnvironmentVariable(
            name='ROS_DOMAIN_ID',
            value=LaunchConfiguration('domain_id')),
        OpaqueFunction(function=_setup),
    ])
