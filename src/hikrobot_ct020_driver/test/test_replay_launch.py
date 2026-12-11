import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_launch_module():
    path = (Path(__file__).parents[1] / 'launch'
            / 'ct020_lidar_replay.launch.py')
    spec = importlib.util.spec_from_file_location('ct020_replay_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _load_launch_module()


def _make_bag(tmp_path, marker='VALIDATED'):
    session = tmp_path / 'session'
    bag = session / 'rosbag2'
    bag.mkdir(parents=True)
    (bag / 'metadata.yaml').write_text('rosbag2_bagfile_information: {}\n')
    (bag / 'rosbag2_0.db3').write_bytes(b'sqlite-placeholder')
    if marker:
        (session / marker).write_text(marker + '\n')
    return session, bag


def test_default_targets_the_validated_10hz_session():
    assert '20260810T082454Z_first_60s_pubqueue' in (
        LAUNCH.DEFAULT_BAG_PATH)
    assert LAUNCH.DEFAULT_DOMAIN_ID == '88'
    assert LAUNCH.DEFAULT_START_OFFSET_S == '13.0'


def test_installed_replay_resources_are_present():
    share = Path(LAUNCH.get_package_share_directory(
        'hikrobot_ct020_driver'))
    expected = (
        'launch/ct020_lidar_replay.launch.py',
        'config/ct020_lidar_replay_qos.yaml',
        'rviz/ct020_lidar_replay.rviz',
        'rviz/ct020_lidar_only_replay.rviz',
        'rviz/gnss_nav_replay.rviz',
    )
    for relative_path in expected:
        assert (share / relative_path).is_file(), relative_path


def test_launch_description_can_be_constructed():
    description = LAUNCH.generate_launch_description()
    assert description is not None


def test_resolve_accepts_session_or_rosbag_directory(tmp_path):
    session, bag = _make_bag(tmp_path)
    expected = str(bag.resolve())
    assert LAUNCH._resolve_bag_path(session) == expected
    assert LAUNCH._resolve_bag_path(bag) == expected


def test_resolve_accepts_validated_with_gaps_session(tmp_path):
    session, bag = _make_bag(tmp_path, marker='VALIDATED_WITH_GAPS')
    assert LAUNCH._resolve_bag_path(session) == str(bag.resolve())


@pytest.mark.parametrize('marker', [None, 'INVALID', 'ABORTED'])
def test_require_validated_rejects_nonvalidated_session(tmp_path, marker):
    session, _ = _make_bag(tmp_path, marker=marker)
    with pytest.raises(ValueError, match='validated marker'):
        LAUNCH._resolve_bag_path(session, require_validated=True)


def test_conflicting_state_marker_is_rejected(tmp_path):
    session, _ = _make_bag(tmp_path)
    (session / 'INVALID').write_text('INVALID\n')
    with pytest.raises(ValueError, match='conflicting'):
        LAUNCH._resolve_bag_path(session, require_validated=True)


def test_pending_marker_is_rejected_even_for_diagnostic_backend(tmp_path):
    session, _ = _make_bag(tmp_path, marker='VALIDATION_PENDING')
    for require_validated in (True, False):
        with pytest.raises(ValueError, match='still pending'):
            LAUNCH._resolve_bag_path(
                session, require_validated=require_validated)


def test_explicit_failure_diagnosis_can_disable_marker_gate(tmp_path):
    session, bag = _make_bag(tmp_path, marker='INVALID')
    assert LAUNCH._resolve_bag_path(
        session, require_validated=False) == str(bag.resolve())


def test_missing_metadata_or_database_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='metadata.yaml'):
        LAUNCH._resolve_bag_path(tmp_path)
    bag = tmp_path / 'bag'
    bag.mkdir()
    (bag / 'metadata.yaml').write_text('metadata\n')
    with pytest.raises(ValueError, match='db3'):
        LAUNCH._resolve_bag_path(bag, require_validated=False)


def test_bag_command_is_read_only_and_topic_bounded(tmp_path):
    _, bag = _make_bag(tmp_path)
    qos = tmp_path / 'qos.yaml'
    qos.write_text('/iv_points: {}\n')
    command = LAUNCH._build_bag_command(
        str(bag), str(qos), 0.5, 13.0, True)
    assert command[:4] == ['ros2', 'bag', 'play', str(bag)]
    assert '--clock' in command
    assert '--loop' in command
    assert '--topics' in command
    assert tuple(command[command.index('--topics') + 1:]) == (
        LAUNCH.REPLAY_TOPICS)
    assert 'ct020_driver_node' not in command
    assert 'ct020_gpio_trigger_node' not in command


@pytest.mark.parametrize(
    ('view_mode', 'topics'),
    [
        ('joint', LAUNCH.REPLAY_TOPICS),
        ('lidar', ('/iv_points',)),
        ('camera', ('/camera/image_raw', '/camera/camera_info')),
        ('gnss', ('/gnss/nav',)),
    ])
def test_bag_command_is_bounded_by_view_mode(
        tmp_path, view_mode, topics):
    _, bag = _make_bag(tmp_path)
    qos = tmp_path / 'qos.yaml'
    qos.write_text('/iv_points: {}\n')
    command = LAUNCH._build_bag_command(
        str(bag), str(qos), 4.0, 0.0, False, view_mode)
    assert tuple(command[command.index('--topics') + 1:]) == topics


def test_invalid_view_mode_is_rejected():
    with pytest.raises(ValueError, match='view_mode'):
        LAUNCH._validate_view_mode('unsupported')


def test_gnss_loop_is_rejected_until_track_state_can_reset():
    with pytest.raises(ValueError, match='does not reset across rosbag'):
        LAUNCH._validate_loop_support('gnss', True)
    for view_mode in ('joint', 'lidar', 'camera'):
        LAUNCH._validate_loop_support(view_mode, True)
    LAUNCH._validate_loop_support('gnss', False)


def test_image_processing_is_available_for_joint_and_camera_only():
    source = (Path(__file__).parents[1] / 'launch' /
              'ct020_lidar_replay.launch.py').read_text()
    assert "view_mode == 'joint' and (show_rviz or show_rqt)" in source
    assert "view_mode == 'camera' or" in source
    assert "view_mode == 'gnss'" in source
    assert "package='autohar_gnss_nav_visualizer'" in source


def test_player_exit_propagates_failure_and_allows_shutdown():
    running = SimpleNamespace(is_shutdown=False)
    actions = LAUNCH._on_player_exit(
        SimpleNamespace(returncode=0), running)
    assert len(actions) == 1
    with pytest.raises(RuntimeError, match='code 3'):
        LAUNCH._on_player_exit(SimpleNamespace(returncode=3), running)
    shutting_down = SimpleNamespace(is_shutdown=True)
    assert LAUNCH._on_player_exit(
        SimpleNamespace(returncode=-15), shutting_down) == []


def test_required_replay_process_exits_are_linked_to_shutdown():
    running = SimpleNamespace(is_shutdown=False)
    shutting_down = SimpleNamespace(is_shutdown=True)
    assert len(LAUNCH._on_rviz_exit(
        SimpleNamespace(returncode=0), running)) == 1
    with pytest.raises(RuntimeError, match='RViz.*code 2'):
        LAUNCH._on_rviz_exit(SimpleNamespace(returncode=2), running)
    with pytest.raises(RuntimeError, match='image processing.*code 0'):
        LAUNCH._on_image_proc_exit(SimpleNamespace(returncode=0), running)
    with pytest.raises(RuntimeError, match='image processing.*code 3'):
        LAUNCH._on_image_proc_exit(SimpleNamespace(returncode=3), running)
    assert len(LAUNCH._on_rqt_exit(
        SimpleNamespace(returncode=0), running)) == 1
    for callback in (
            LAUNCH._on_rviz_exit,
            LAUNCH._on_image_proc_exit,
            LAUNCH._on_rqt_exit):
        assert callback(SimpleNamespace(returncode=-15), shutting_down) == []


def test_replay_domain_lock_is_exclusive_and_recoverable(tmp_path):
    lock_root = tmp_path / 'locks'
    first = LAUNCH._acquire_replay_lock(232, lock_root=lock_root)
    try:
        with pytest.raises(RuntimeError, match='already owns'):
            LAUNCH._acquire_replay_lock(232, lock_root=lock_root)
    finally:
        first.close()
    second = LAUNCH._acquire_replay_lock(232, lock_root=lock_root)
    second.close()


def test_replay_domain_idle_check_uses_context_environment(monkeypatch):
    recorded = {}

    def fake_run(command, **kwargs):
        recorded['command'] = command
        recorded['kwargs'] = kwargs
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(LAUNCH.subprocess, 'run', fake_run)
    context = SimpleNamespace(environment={
        'ROS_DOMAIN_ID': '88',
        'ROS_LOCALHOST_ONLY': '1',
        'RMW_IMPLEMENTATION': 'rmw_fastrtps_cpp',
    })
    LAUNCH._assert_replay_domain_idle(context, 88)
    assert recorded['command'] == [
        'ros2', 'node', 'list', '--no-daemon', '--spin-time', '1.0']
    assert recorded['kwargs']['shell'] is False
    assert recorded['kwargs']['timeout'] == LAUNCH.DOMAIN_DISCOVERY_TIMEOUT_S
    assert recorded['kwargs']['env']['ROS_DOMAIN_ID'] == '88'


def test_replay_domain_idle_check_rejects_nodes_and_errors(monkeypatch):
    context = SimpleNamespace(environment={'ROS_DOMAIN_ID': '88'})
    monkeypatch.setattr(
        LAUNCH.subprocess,
        'run',
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout='/old_replay\n', stderr=''))
    with pytest.raises(RuntimeError, match='already in use'):
        LAUNCH._assert_replay_domain_idle(context, 88)
    monkeypatch.setattr(
        LAUNCH.subprocess,
        'run',
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout='', stderr='discovery failed'))
    with pytest.raises(RuntimeError, match='discovery failed'):
        LAUNCH._assert_replay_domain_idle(context, 88)
    monkeypatch.setattr(
        LAUNCH.subprocess,
        'run',
        lambda *args, **kwargs: (_ for _ in ()).throw(
            LAUNCH.subprocess.TimeoutExpired(args[0], 5.0)))
    with pytest.raises(RuntimeError, match='ROS/DDS discovery timed out'):
        LAUNCH._assert_replay_domain_idle(context, 88)
    monkeypatch.setattr(
        LAUNCH.subprocess, 'run',
        lambda *args, **kwargs: (_ for _ in ()).throw(
            FileNotFoundError('ros2 executable missing')))
    with pytest.raises(RuntimeError, match='cannot execute ros2 node list'):
        LAUNCH._assert_replay_domain_idle(context, 88)


@pytest.mark.parametrize('value', ['true', '1', 'YES', 'on'])
def test_parse_bool_accepts_true(value):
    assert LAUNCH._parse_bool(value, 'option') is True


@pytest.mark.parametrize('value', ['false', '0', 'NO', 'off'])
def test_parse_bool_accepts_false(value):
    assert LAUNCH._parse_bool(value, 'option') is False


@pytest.mark.parametrize('rate', ['0.01', '0.05', '0.5', '1', '4', '5', '10'])
def test_positive_playback_rates_reach_rosbag(rate):
    parsed = LAUNCH._validate_rate(rate)
    command = LAUNCH._build_bag_command('/bag', '/qos.yaml', rate, 0, False)
    assert float(command[command.index('--rate') + 1]) == parsed


@pytest.mark.parametrize('rate', ['0', '-1', 'nan', 'inf', '-inf', 'abc', None])
def test_invalid_playback_rates_are_rejected(rate):
    with pytest.raises(ValueError, match='finite positive'):
        LAUNCH._build_bag_command('/bag', '/qos.yaml', rate, 0, False)


def test_numeric_contracts_are_bounded():
    assert LAUNCH._validate_float('0.5', 'offset', 0.0, 3600.0) == 0.5
    assert LAUNCH._validate_domain_id('88') == 88
    assert LAUNCH._validate_integer('5000', 'points', 2, 100000) == 5000
    assert LAUNCH._validate_float('5000', 'start_offset_s', 0.0, None) == 5000.0
    with pytest.raises(ValueError, match='start_offset_s'):
        LAUNCH._validate_float('-0.01', 'start_offset_s', 0.0, None)
    for invalid in ('nan', 'inf', '-inf'):
        with pytest.raises(ValueError, match='start_offset_s'):
            LAUNCH._validate_float(invalid, 'start_offset_s', 0.0, None)
    with pytest.raises(ValueError, match='domain_id'):
        LAUNCH._validate_domain_id('233')
    with pytest.raises(ValueError, match='points'):
        LAUNCH._validate_integer('1', 'points', 2, 100000)
