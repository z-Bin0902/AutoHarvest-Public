import importlib.util
from pathlib import Path

import pytest


def _load_launch_module():
    path = (Path(__file__).parents[1] / 'launch'
            / 'ct020_hardware_trigger.launch.py')
    spec = importlib.util.spec_from_file_location('ct020_trigger_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _load_launch_module()


def test_project_camera_default_is_exact_device():
    assert LAUNCH.DEFAULT_DEVICE_ID == (
        'Hikrobot-MV-CT020G-60GC01-MAX-DA8016226')
    assert LAUNCH.DEFAULT_START_ENABLED == 'false'
    assert LAUNCH.DEFAULT_PACKET_SIZE == '0'
    assert LAUNCH.DEFAULT_MIN_PACKET_SIZE == '7000'


def test_device_id_must_be_explicit():
    assert LAUNCH._validate_device_id('camera-id') == 'camera-id'
    with pytest.raises(ValueError, match='device_id'):
        LAUNCH._validate_device_id('  ')


@pytest.mark.parametrize('frequency', [10.0, 15.0, 20.0, 30.0])
def test_validated_frequencies_accept_default_timing(frequency):
    assert LAUNCH._validate_timing(
        frequency, 1000, 10000, 15000.0) == frequency


@pytest.mark.parametrize('frequency', [0.0, 9.0, 10.5, 25.0, 31.0])
def test_unvalidated_frequency_is_rejected(frequency):
    with pytest.raises(ValueError, match='frequency_hz'):
        LAUNCH._validate_timing(frequency, 1000, 10000, 10000.0)


def test_exposure_and_lateness_must_fit_period():
    with pytest.raises(ValueError, match='exposure_time_us.*max_lateness_us'):
        LAUNCH._validate_timing(30.0, 1000, 10000, 24000.0)


def test_lateness_must_be_less_than_half_period():
    with pytest.raises(ValueError, match='max_lateness_us'):
        LAUNCH._validate_timing(30.0, 1000, 17000, 10000.0)


def test_bounded_publish_pipeline_contract():
    assert LAUNCH._validate_publish_pipeline(
        16, 16, 0.5, 3.0) == (16, 16, 0.5, 3.0)
    with pytest.raises(ValueError, match='publish_queue_depth'):
        LAUNCH._validate_publish_pipeline(16, 8, 0.5, 3.0)
    with pytest.raises(ValueError, match='publish_queue_max_age_s'):
        LAUNCH._validate_publish_pipeline(16, 16, 0.6, 3.0)


@pytest.mark.parametrize('value', ['true', 'TRUE', '1', 'yes', 'on'])
def test_parse_bool_accepts_true_values(value):
    assert LAUNCH._parse_bool(value, 'start_enabled') is True


@pytest.mark.parametrize('value', ['false', 'FALSE', '0', 'no', 'off'])
def test_parse_bool_accepts_false_values(value):
    assert LAUNCH._parse_bool(value, 'start_enabled') is False


def test_parse_bool_rejects_invalid_value():
    with pytest.raises(ValueError, match='start_enabled'):
        LAUNCH._parse_bool('maybe', 'start_enabled')


def test_supervision_contract_rejects_stale_launch_contract():
    assert LAUNCH._validate_supervision_contract(
        'child_exit_shutdown_v1') == 'child_exit_shutdown_v1'
    with pytest.raises(ValueError, match='supervision_contract'):
        LAUNCH._validate_supervision_contract('none')


def test_setup_registers_fail_closed_exit_handlers(monkeypatch):
    values = {
        'camera_params': '/tmp/camera.yaml',
        'trigger_params': '/tmp/trigger.yaml',
        'device_id': 'camera-id',
        'camera_frame_id': 'camera_optical_link',
        'supervision_contract': 'child_exit_shutdown_v1',
        'start_enabled': 'false',
        'frequency_hz': '10',
        'pulse_width_us': '1000',
        'max_lateness_us': '10000',
        'cpu_affinity': '7',
        'supervisor_stop_file': '/tmp/supervisor.stop',
        'guard_fault_file': '/tmp/guard.fault',
        'continue_on_runtime_faults': 'false',
        'n_buffers': '16',
        'socket_buffer_bytes': '8388608',
        'packet_size': '0',
        'minimum_packet_size': '7000',
        'publish_queue_depth': '16',
        'publish_queue_max_age_s': '0.5',
        'publish_drain_timeout_s': '3.0',
        'exposure_time_us': '10000',
        'gain': '0.0',
        'software_auto_gain': 'false',
        'software_auto_exposure': 'false',
    }

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    actions = LAUNCH._setup(object())
    assert len(actions) == 4
    assert sum(isinstance(action, LAUNCH.RegisterEventHandler)
               for action in actions) == 2

    values['software_auto_gain'] = 'true'
    with pytest.raises(ValueError, match='fixed 4000'):
        LAUNCH._setup(object())
    values['exposure_time_us'] = '4000'
    assert len(LAUNCH._setup(object())) == 4

    values['software_auto_exposure'] = 'true'
    timing_calls = []
    original_timing = LAUNCH._validate_timing
    def checked_timing(*args):
        timing_calls.append(args[-1])
        return original_timing(*args)
    monkeypatch.setattr(LAUNCH, '_validate_timing', checked_timing)
    assert len(LAUNCH._setup(object())) == 4
    assert timing_calls[-1] == 15000.0  # Validate worst case, not initial 4ms.
    values['exposure_time_us'] = '15000'
    assert len(LAUNCH._setup(object())) == 4
    values['exposure_time_us'] = '15001'
    with pytest.raises(ValueError, match='4000..15000'):
        LAUNCH._setup(object())
    values['exposure_time_us'] = '4000'
    values['software_auto_gain'] = 'false'
    with pytest.raises(ValueError, match='requires software_auto_gain'):
        LAUNCH._setup(object())
    values['software_auto_gain'] = 'true'

    values['continue_on_runtime_faults'] = 'true'
    actions = LAUNCH._setup(object())
    assert len(actions) == 2
    assert not any(isinstance(action, LAUNCH.RegisterEventHandler)
                   for action in actions)
