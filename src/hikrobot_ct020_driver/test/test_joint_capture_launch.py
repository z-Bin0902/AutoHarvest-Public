import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from ament_index_python.packages import get_package_share_directory


def _load_launch_module():
    path = (Path(__file__).parents[1] / 'launch'
            / 'ct020_joint_capture.launch.py')
    spec = importlib.util.spec_from_file_location(
        'ct020_joint_capture_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _load_launch_module()


def test_defaults_are_unlimited_and_fail_closed():
    assert LAUNCH.DEFAULT_DURATION_S == '0'
    assert LAUNCH.DEFAULT_CAPTURE_ROOT == 'auto'
    assert LAUNCH.DEFAULT_DEFER_VALIDATION == 'false'
    assert float(LAUNCH.SIGTERM_TIMEOUT_S) >= 600.0
    assert float(LAUNCH.SIGKILL_TIMEOUT_S) >= 30.0


def test_installed_joint_capture_resource_is_present():
    share = Path(get_package_share_directory(
        'hikrobot_ct020_driver'))
    assert (share / 'launch' / 'ct020_joint_capture.launch.py').is_file()


def test_launch_description_can_be_constructed():
    assert LAUNCH.generate_launch_description() is not None


@pytest.mark.parametrize('label', [
    'capture', 'field_001', 'a.b-c_1', 'A' * 64,
])
def test_session_label_accepts_safe_values(label):
    assert LAUNCH._validate_session_label(label) == label


@pytest.mark.parametrize('label', [
    '', ' bad', 'bad label', '../bad', 'bad/name', 'A' * 65, 'bad\nname',
])
def test_session_label_rejects_unsafe_values(label):
    with pytest.raises(ValueError, match='session_label'):
        LAUNCH._validate_session_label(label)


@pytest.mark.parametrize('value, expected', [
    ('0', '0'), ('00', '0'), ('10', '10'), ('9999999', '9999999'),
])
def test_duration_accepts_manual_or_bounded_integer(value, expected):
    assert LAUNCH._validate_duration(value) == expected


@pytest.mark.parametrize('value', [
    '-1', '1', '9', '1.0', '10000000', '', ' 10',
])
def test_duration_rejects_invalid_values(value):
    with pytest.raises(ValueError, match='duration'):
        LAUNCH._validate_duration(value)


@pytest.mark.parametrize('value', [
    'relative/path', '/', '/etc/captures',
    '/home/router/Data/ws_AutoHar_v2.0',
    '/mnt/capture\nroot',
])
def test_capture_root_rejects_relative_or_protected_paths(value):
    with pytest.raises(ValueError, match='capture_root'):
        LAUNCH._validate_capture_root(value)


@pytest.mark.parametrize('value', [
    '/home/router/Data/ws_AutoHar_v2.0/src',
    '/home/router/Data/ws_AutoHar_v2.0/src/captures',
])
def test_capture_root_rejects_workspace_code_tree(value):
    with pytest.raises(ValueError, match='workspace'):
        LAUNCH._validate_capture_root(value)


def test_capture_root_rejects_symlink_into_workspace_code_tree(tmp_path):
    alias = tmp_path / 'source-alias'
    alias.symlink_to(
        Path(LAUNCH.WORKSPACE_ROOT) / 'src', target_is_directory=True)
    with pytest.raises(ValueError, match='workspace'):
        LAUNCH._validate_capture_root(alias / 'captures')


def test_capture_root_rejects_symlink_to_other_directory(tmp_path):
    target = tmp_path / 'target'
    target.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='symbolic links'):
        LAUNCH._validate_capture_root(alias)


def test_capture_root_accepts_existing_directory_with_spaces(tmp_path):
    value = tmp_path / 'capture disk'
    value.mkdir()
    assert LAUNCH._validate_capture_root(value) == str(value.resolve())


def test_capture_root_accepts_auto_sentinel():
    assert LAUNCH._validate_capture_root('auto') == 'auto'


def test_capture_root_rejects_missing_directory(tmp_path):
    value = tmp_path / 'not-mounted'
    with pytest.raises(ValueError, match='already exist'):
        LAUNCH._validate_capture_root(value)


def test_command_delegates_only_to_supervisor():
    command = LAUNCH._build_command(
        'field_001', '0', '/mnt/capture disk', False)
    assert command == [
        '/bin/bash', LAUNCH.SUPERVISOR_SCRIPT, 'run', 'field_001',
        '--duration', '0', '--capture-root', '/mnt/capture disk',
    ]
    joined = ' '.join(command)
    for forbidden in (
            'skip-preflight', 'skip-validate', 'seyond_node',
            'ct020_driver_node', 'ros2 bag record'):
        assert forbidden not in joined
    assert '--yes' not in command
    assert LAUNCH._build_command(
        'field_001', '60', '/mnt/captures', True)[-1] == '--yes'
    auto_command = LAUNCH._build_command('field_001', '60', 'auto', True)
    assert '--capture-root' not in auto_command
    assert 'auto' not in auto_command
    load_command = LAUNCH._build_command(
        'field_001', '60', 'auto', True, True)
    assert load_command[-1] == '--allow-live-view-load'
    deferred_command = LAUNCH._build_command(
        'field_001', '60', 'auto', True,
        defer_validation=True)
    assert deferred_command[-1] == '--defer-validation'


def test_setup_auto_delegates_selection_to_supervisor(monkeypatch):
    values = {
        'session_label': 'field_001',
        'duration': '0',
        'capture_root': 'auto',
        'assume_yes': 'true',
        'allow_live_view_load': 'false',
        'defer_validation': 'false',
    }
    recorded = {}

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    monkeypatch.setattr(
        LAUNCH, 'ExecuteProcess',
        lambda **kwargs: recorded.update(kwargs) or 'process')
    assert LAUNCH._setup(object()) == ['process']
    assert '--capture-root' not in recorded['cmd']


def test_setup_uses_safe_process_contract(monkeypatch, tmp_path):
    values = {
        'session_label': 'field_001',
        'duration': '0',
        'capture_root': str(tmp_path),
        'assume_yes': 'true',
        'allow_live_view_load': 'false',
        'defer_validation': 'false',
    }
    recorded = {}

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    def fake_execute_process(**kwargs):
        recorded.update(kwargs)
        return 'process'

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    monkeypatch.setattr(LAUNCH, 'ExecuteProcess', fake_execute_process)
    actions = LAUNCH._setup(object())
    assert actions == ['process']
    assert recorded['shell'] is False
    assert recorded['respawn'] is False
    assert recorded['cwd'] == LAUNCH.WORKSPACE_ROOT
    assert float(recorded['sigterm_timeout']) >= 600.0
    assert float(recorded['sigkill_timeout']) >= 30.0
    assert recorded['cmd'][-1] == '--yes'


def test_humble_execute_process_constructs_with_text_timeouts(
        monkeypatch, tmp_path):
    values = {
        'session_label': 'field_001',
        'duration': '0',
        'capture_root': str(tmp_path),
        'assume_yes': 'true',
        'allow_live_view_load': 'false',
        'defer_validation': 'false',
    }

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    actions = LAUNCH._setup(object())
    assert len(actions) == 1
    assert isinstance(actions[0], LAUNCH.ExecuteProcess)


def test_setup_without_acknowledgement_fails_closed(monkeypatch, tmp_path):
    values = {
        'session_label': 'field_001',
        'duration': '0',
        'capture_root': str(tmp_path),
        'assume_yes': 'false',
        'allow_live_view_load': 'false',
        'defer_validation': 'false',
    }

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    with pytest.raises(RuntimeError, match='stdin'):
        LAUNCH._setup(object())


def test_process_exit_preserves_failure_evidence():
    actions = LAUNCH._on_capture_exit(
        SimpleNamespace(returncode=0), object())
    assert len(actions) == 2
    for return_code in (2, 3, 4, -9):
        with pytest.raises(RuntimeError, match=str(return_code)):
            LAUNCH._on_capture_exit(
                SimpleNamespace(returncode=return_code), object())
