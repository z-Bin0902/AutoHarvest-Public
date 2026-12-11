from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

# Test directly without importing ROS-dependent package modules.
_spec = importlib.util.spec_from_file_location(
    'autohar_auto_gain_under_test',
    Path(__file__).parents[1] / 'hikrobot_ct020_driver' / 'auto_gain.py')
module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = module
_spec.loader.exec_module(module)
AutoGainConfig, AutoGainController = module.AutoGainConfig, module.AutoGainController


class FakeCam:
    def __init__(self, gain=6.0, exposure=4000.0, bounds=(0.0, 20.0),
                 allow_exposure=False, exposure_bounds=(23.0, 9993818.0)):
        self.gain, self.exposure, self.bounds = gain, exposure, bounds
        self.writes = []
        self.reject = False
        self.bias = 0.0
        self.fail = False
        self.gain_auto = 0
        self.exposure_auto = 0
        self.allow_exposure = allow_exposure
        self.exposure_bounds = exposure_bounds
        self.exposure_writes = []
        self.exposure_reject = False
        self.exposure_bias = 0.0
        self.exposure_fail = False

    def get_gain_bounds(self):
        return self.bounds

    def get_exposure_time_bounds(self):
        return self.exposure_bounds

    def get_gain(self):
        return self.gain

    def get_exposure_time(self):
        return self.exposure

    def get_gain_auto(self):
        return self.gain_auto

    def get_exposure_time_auto(self):
        return self.exposure_auto

    def set_gain(self, value):
        self.writes.append(value)
        if self.fail:
            raise RuntimeError('SDK unavailable')
        if not self.reject:
            self.gain = value + self.bias

    def set_exposure_time(self, value):
        assert self.allow_exposure, 'exposure must never be written'
        self.exposure_writes.append(value)
        if self.exposure_fail:
            raise RuntimeError('exposure SDK unavailable')
        if not self.exposure_reject:
            self.exposure = value + self.exposure_bias


@pytest.fixture
def clock(monkeypatch):
    value = [100.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: value[0])
    return value


def frame(value=100, width=20, height=20, stride=None, phases=None):
    stride = stride or width
    data = bytearray(stride * height)
    for y in range(height):
        for x in range(width):
            data[y * stride + x] = phases[(y % 2) * 2 + x % 2] if phases else value
    return SimpleNamespace(encoding='bayer_gbrg8', width=width, height=height,
                           step=stride, data=data)


def controller(cam=None, **config):
    cam = cam or FakeCam()
    control = AutoGainController(replace(AutoGainConfig(), **config))
    assert control.attach(cam)['healthy']
    return cam, control


def test_attach_is_read_only_and_intersects_sdk_bounds(clock):
    cam, c = controller(FakeCam(bounds=(2.0, 9.0)))
    assert cam.writes == []
    s = c.snapshot()
    assert s['actual_gain'] == 6.0 and s['actual_exposure_us'] == 4000.0
    assert (s['effective_gain_min'], s['effective_gain_max']) == (2.0, 9.0)


@pytest.mark.parametrize('value, expected, state', [(100, 6.0, 'hold'),
                                                   (50, 7.0, 'adjusted'),
                                                   (150, 4.0, 'adjusted')])
def test_brightness_deadband_and_bounded_steps(clock, value, expected, state):
    cam, c = controller()
    s = c.update(cam, frame(value), clock[0])
    assert s['state'] == state and cam.gain == expected
    assert cam.exposure == 4000.0


def test_full_bayer_phases_and_row_padding(clock):
    cam, c = controller(roi=(0.1, 0.1, 0.9, 0.9))
    s = c.update(cam, frame(width=22, height=22, stride=30, phases=[20, 100, 100, 180]))
    assert s['median'] == 100 and s['p95'] == 180
    assert s['saturation'] == 0 and s['state'] == 'hold'
    assert cam.writes == []


def test_highlights_override_dark_median(clock):
    cam, c = controller()
    s = c.update(cam, frame(phases=[0, 0, 0, 252]))
    assert s['median'] == 63 and s['p95'] == 252 and s['saturation'] == 0.25
    assert s['reason'] == 'highlight protection' and cam.gain == 4.0


def test_roi_excludes_outside_saturated_pixels(clock):
    cam, c = controller(roi=(0.25, 0.25, 0.75, 0.75))
    msg = frame(255, width=40, height=40)
    for y in range(10, 30):
        for x in range(10, 30):
            msg.data[y * 40 + x] = 100
    s = c.update(cam, msg)
    assert s['median'] == 100 and s['saturation'] == 0 and cam.writes == []


def test_sampling_is_bounded(clock):
    cam, c = controller()
    s = c.update(cam, frame(width=1000, height=800))
    assert s['sample_count'] <= 32 * 24 * 4


def test_interval_and_stale_frames_do_not_write(clock):
    cam, c = controller()
    assert c.update(cam, frame(40), clock[0] - 2)['state'] == 'skipped'
    assert cam.writes == []
    clock[0] += 0.5
    assert c.update(cam, frame(40), clock[0])['state'] == 'adjusted'
    clock[0] += 0.1
    assert c.update(cam, frame(40), clock[0]) is None
    assert cam.writes == [7.0]


@pytest.mark.parametrize('gain,value,state', [(0.0, 255, 'gain_min'), (12.0, 10, 'gain_max')])
def test_gain_bounds_hold_without_windup(clock, gain, value, state):
    cam, c = controller(FakeCam(gain=gain), gain_max=12.0)
    for _ in range(3):
        assert c.update(cam, frame(value))['state'] == state
        clock[0] += 0.5
    assert cam.writes == []


@pytest.mark.parametrize('kind', ['reject', 'mismatch', 'exception', 'exposure'])
def test_fault_freezes_future_writes(clock, kind):
    cam, c = controller()
    if kind == 'reject':
        cam.reject = True
    elif kind == 'mismatch':
        cam.bias = 0.3
    elif kind == 'exception':
        cam.fail = True
    else:
        cam.exposure = 4500
    s = c.update(cam, frame(40))
    assert not s['healthy'] and s['state'] == 'fault' and s['reason']
    writes = len(cam.writes)
    clock[0] += 1
    assert c.update(cam, frame(40)) is None
    assert len(cam.writes) == writes and cam.exposure == (4500 if kind == 'exposure' else 4000)


def test_slow_read_backs_off_before_write(clock, monkeypatch):
    cam, c = controller()
    def slow_gain():
        clock[0] += 0.030
        return cam.gain
    monkeypatch.setattr(cam, 'get_gain', slow_gain)
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'throttled'
    assert s['control_call_ms'] >= 29.9 and cam.writes == []


def test_slow_write_is_read_back_then_backs_off(clock, monkeypatch):
    cam, c = controller()
    def slow_set(value):
        cam.writes.append(value)
        cam.gain = value
        clock[0] += 0.030
    monkeypatch.setattr(cam, 'set_gain', slow_set)
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'throttled' and s['actual_gain'] == 7.0 and s['actual_exposure_us'] == 4000


@pytest.mark.parametrize('field', ['gain_auto', 'exposure_auto'])
def test_hardware_auto_must_be_off(clock, field):
    cam = FakeCam()
    setattr(cam, field, 2)
    s = AutoGainController().attach(cam)
    assert not s['healthy'] and 'must be off' in s['reason'] and cam.writes == []


@pytest.mark.parametrize('config', [dict(roi=(0.5, 0, 0.1, 1)), dict(gain_min=13, gain_max=12),
                                    dict(interval_s=0), dict(fixed_exposure_us=5000),
                                    dict(target=float('nan'))])
def test_invalid_configuration_is_a_diagnostic_fault(clock, config):
    cam = FakeCam()
    s = AutoGainController(replace(AutoGainConfig(), **config)).attach(cam)
    assert not s['healthy'] and cam.writes == []


def test_invalid_frame_skips_and_recovers(clock):
    cam, c = controller()
    msg = frame(50)
    msg.data = bytearray(1)
    assert c.update(cam, msg)['state'] == 'skipped'
    assert c.snapshot()['healthy'] and cam.writes == []
    clock[0] += 0.5
    assert c.update(cam, frame(50))['state'] == 'adjusted'


def test_exposure_change_during_gain_write_is_detected(clock, monkeypatch):
    cam, c = controller()
    def disturbed_set(value):
        cam.gain = value
        cam.exposure = 5000
    monkeypatch.setattr(cam, 'set_gain', disturbed_set)
    s = c.update(cam, frame(50))
    assert not s['healthy'] and s['actual_exposure_us'] == 5000
    assert 'exposure' in s['reason']


@pytest.mark.parametrize('near_limit', ['p95', 'saturation'])
def test_highlight_headroom_prevents_gain_rebound(clock, near_limit):
    cam, c = controller()
    if near_limit == 'p95':
        msg = frame(phases=[20, 20, 20, 230])
    else:
        msg = frame(50)
        msg.data[2 * msg.step + 2] = 250
    s = c.update(cam, msg)
    assert s['median'] < 90
    assert s['p95'] < 235 and s['saturation'] <= 0.005
    assert s['state'] == 'hold' and s['reason'] == 'highlight headroom'
    assert cam.writes == [] and cam.gain == 6.0


def test_controller_does_not_retain_camera_lease(clock):
    import gc
    import weakref

    cam, c = controller()
    reference = weakref.ref(cam)
    del cam
    gc.collect()
    assert reference() is None
    replacement = FakeCam()
    s = c.update(replacement, frame(40))
    assert not s['healthy'] and 'changed' in s['reason']
    assert replacement.writes == []


def test_quantized_upper_limit_holds_and_can_decrease(clock):
    cam, c = controller(FakeCam(gain=11.5), gain_max=12.0)
    cam.bias = -0.0094
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['actual_gain'] == pytest.approx(11.9906)
    clock[0] += 0.5
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'gain_max'
    assert cam.writes == [12.0]
    clock[0] += 0.5
    s = c.update(cam, frame(150))
    assert s['healthy'] and s['state'] == 'adjusted'
    assert s['actual_gain'] < 11.9906 and len(cam.writes) == 2


def joint_controller(**kwargs):
    return controller(FakeCam(allow_exposure=True, **kwargs), auto_exposure=True)


def test_joint_attach_is_read_only_and_intersects_both_hardware_ranges(clock):
    cam, c = joint_controller(bounds=(0.0, 23.9812), exposure_bounds=(3000.0, 9500.0))
    s = c.snapshot()
    assert (s['effective_gain_min'], s['effective_gain_max']) == (0.0, 23.9812)
    assert (s['effective_exposure_min_us'], s['effective_exposure_max_us']) == (4000.0, 9500.0)
    assert cam.writes == cam.exposure_writes == []


def test_joint_darkness_raises_exposure_before_gain_one_write_per_update(clock):
    cam, c = joint_controller()
    for expected in [6000, 8000, 10000, 12000, 14000, 15000]:
        before = len(cam.writes) + len(cam.exposure_writes)
        s = c.update(cam, frame(40))
        assert s['healthy'] and s['last_control'] == 'exposure'
        assert s['requested_exposure_us'] == s['actual_exposure_us'] == expected
        assert cam.gain == 6.0 and len(cam.writes) + len(cam.exposure_writes) == before + 1
        clock[0] += 0.5
    s = c.update(cam, frame(40))
    assert s['last_control'] == 'gain' and cam.gain == 7.0 and cam.exposure == 15000
    assert cam.exposure_writes == [6000, 8000, 10000, 12000, 14000, 15000]


@pytest.mark.parametrize('image', [frame(150), frame(phases=[0, 0, 0, 252])])
def test_joint_bright_or_highlight_reduces_gain_before_exposure(clock, image):
    cam, c = joint_controller(gain=1.0, exposure=10000.0)
    s = c.update(cam, image)
    assert s['healthy'] and s['last_control'] == 'gain'
    assert cam.gain == 0.0 and cam.exposure == 10000 and cam.exposure_writes == []
    clock[0] += 0.5
    s = c.update(cam, image)
    assert s['healthy'] and s['last_control'] == 'exposure'
    assert cam.gain == 0.0 and cam.exposure == 7000


def test_joint_exposure_lower_bound_clamps_last_step(clock):
    cam, c = joint_controller(gain=0.0, exposure=5000.0)
    s = c.update(cam, frame(150))
    assert s['healthy'] and cam.exposure == 4000 and cam.exposure_writes == [4000]
    clock[0] += 0.5
    assert c.update(cam, frame(150))['state'] == 'controls_min'
    assert cam.exposure_writes == [4000] and cam.writes == []


def test_joint_full_dark_to_bright_range_respects_limits(clock):
    cam, c = joint_controller(gain=0.0, bounds=(0, 23.9812))
    for _ in range(65):
        s = c.update(cam, frame(20))
        assert s['healthy'] and 0 <= cam.gain <= 23.9812 and 4000 <= cam.exposure <= 15000
        clock[0] += 0.5
    assert s['state'] == 'controls_max' and cam.exposure == 15000 and cam.gain == 23.9812
    writes_at_limit = len(cam.writes) + len(cam.exposure_writes)
    assert c.update(cam, frame(20))['state'] == 'controls_max'
    assert len(cam.writes) + len(cam.exposure_writes) == writes_at_limit
    clock[0] += 0.5
    for _ in range(35):
        s = c.update(cam, frame(200))
        assert s['healthy'] and 0 <= cam.gain <= 23.9812 and 4000 <= cam.exposure <= 15000
        clock[0] += 0.5
    assert s['state'] == 'controls_min' and cam.gain == 0 and cam.exposure == 4000
    assert all(0 <= value <= 23.9812 for value in cam.writes)
    assert all(4000 <= value <= 15000 for value in cam.exposure_writes)


def test_joint_quantized_exposure_upper_limit_moves_on_to_gain(clock):
    cam, c = joint_controller(exposure=14500.0)
    cam.exposure_bias = -0.5
    s = c.update(cam, frame(40))
    assert s['healthy'] and cam.exposure == 14999.5
    clock[0] += 0.5
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['last_control'] == 'gain'
    assert cam.exposure_writes == [15000] and cam.writes == [7.0]


@pytest.mark.parametrize('kind', ['reject', 'mismatch', 'exception'])
def test_joint_exposure_sdk_fault_freezes_future_writes(clock, kind):
    cam, c = joint_controller()
    if kind == 'reject':
        cam.exposure_reject = True
    elif kind == 'mismatch':
        cam.exposure_bias = 2.0
    else:
        cam.exposure_fail = True
    s = c.update(cam, frame(40))
    assert not s['healthy'] and 'exposure' in s['reason']
    assert len(cam.exposure_writes) == 1 and cam.writes == []
    clock[0] += 1
    assert c.update(cam, frame(40)) is None and len(cam.exposure_writes) == 1


@pytest.mark.parametrize('field,value', [('gain', float('nan')), ('exposure', float('inf')),
                                        ('gain', 31.0), ('exposure', 15001.0)])
def test_joint_invalid_starting_controls_do_not_write(clock, field, value):
    cam = FakeCam(allow_exposure=True)
    setattr(cam, field, value)
    s = AutoGainController(AutoGainConfig(auto_exposure=True)).attach(cam)
    assert not s['healthy'] and cam.writes == cam.exposure_writes == []


@pytest.mark.parametrize('config', [dict(exposure_min_us=16000), dict(exposure_step_up_us=0),
                                    dict(exposure_max_us=float('nan')), dict(auto_exposure='yes')])
def test_joint_invalid_configuration_never_writes(clock, config):
    cam = FakeCam(allow_exposure=True)
    c = AutoGainController(replace(AutoGainConfig(auto_exposure=True), **config))
    assert not c.attach(cam)['healthy'] and cam.writes == cam.exposure_writes == []


@pytest.mark.parametrize('bounds', [(16000, 20000), (float('nan'), 10000), (10000, 4000)])
def test_joint_invalid_hardware_exposure_bounds_freeze(clock, bounds):
    cam = FakeCam(allow_exposure=True, exposure_bounds=bounds)
    s = AutoGainController(AutoGainConfig(auto_exposure=True)).attach(cam)
    assert not s['healthy'] and cam.writes == cam.exposure_writes == []


@pytest.mark.parametrize('field,value', [('gain', 5.0), ('exposure', 5000.0)])
def test_joint_external_control_changes_freeze_before_write(clock, field, value):
    cam, c = joint_controller()
    setattr(cam, field, value)
    s = c.update(cam, frame(40))
    assert not s['healthy'] and 'outside this controller' in s['reason']
    assert cam.writes == cam.exposure_writes == []


@pytest.mark.parametrize('actuator', ['gain', 'exposure'])
def test_joint_other_control_changed_during_write_freezes(clock, monkeypatch, actuator):
    cam, c = joint_controller(exposure=5000)
    if actuator == 'gain':
        def disturbed_set(value):
            cam.gain = value
            cam.exposure += 1000
        monkeypatch.setattr(cam, 'set_gain', disturbed_set)
        image = frame(150)
        expected = 'exposure changed during gain write'
    else:
        def disturbed_set(value):
            cam.exposure = value
            cam.gain += 0.5
        monkeypatch.setattr(cam, 'set_exposure_time', disturbed_set)
        image = frame(40)
        expected = 'gain changed during exposure write'
    s = c.update(cam, image)
    assert not s['healthy'] and s['reason'] == expected


def test_joint_highlight_headroom_holds_both_controls(clock):
    cam, c = joint_controller()
    s = c.update(cam, frame(phases=[20, 20, 20, 230]))
    assert s['healthy'] and s['state'] == 'hold' and s['reason'] == 'highlight headroom'
    assert s['last_control'] == 'none' and cam.writes == cam.exposure_writes == []


def test_joint_rate_limit_applies_to_exposure(clock):
    cam, c = joint_controller()
    assert c.update(cam, frame(40))['last_control'] == 'exposure'
    clock[0] += 0.1
    assert c.update(cam, frame(40)) is None
    assert cam.exposure_writes == [6000] and cam.writes == []


def test_joint_slow_exposure_write_is_read_back_then_backs_off(clock, monkeypatch):
    cam, c = joint_controller()
    def slow_set(value):
        cam.exposure_writes.append(value)
        cam.exposure = value
        clock[0] += 0.03
    monkeypatch.setattr(cam, 'set_exposure_time', slow_set)
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'throttled'
    assert s['actual_exposure_us'] == 6000 and s['actual_gain'] == 6


def test_gain_only_mode_never_needs_exposure_write_or_bounds(clock, monkeypatch):
    cam, c = controller()
    def forbidden():
        raise AssertionError('gain-only mode does not query exposure bounds')
    monkeypatch.setattr(cam, 'get_exposure_time_bounds', forbidden)
    assert c.attach(cam)['healthy']
    for value in [20, 200, 20, 100]:
        assert c.update(cam, frame(value))['healthy']
        clock[0] += 0.5
    assert cam.exposure_writes == [] and cam.exposure == 4000


def test_slow_read_only_attach_is_allowed_but_runtime_read_backs_off(clock, monkeypatch):
    cam = FakeCam(allow_exposure=True)
    def slow_gain():
        clock[0] += 0.030
        return cam.gain
    monkeypatch.setattr(cam, 'get_gain', slow_gain)
    c = AutoGainController(AutoGainConfig(auto_exposure=True))
    s = c.attach(cam)
    assert s['healthy'] and s['state'] == 'ready' and s['control_call_ms'] >= 29.9
    assert cam.writes == cam.exposure_writes == []
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'throttled' and 'budget' in s['reason']
    assert cam.writes == cam.exposure_writes == []


def test_slow_success_recovers_after_backoff(clock, monkeypatch):
    cam, c = joint_controller()
    original = cam.get_gain
    def slow_gain():
        clock[0] += 0.027
        return original()
    monkeypatch.setattr(cam, 'get_gain', slow_gain)
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'throttled'
    assert s['slow_control_count'] == s['consecutive_slow_controls'] == 1
    assert cam.exposure_writes == []
    monkeypatch.setattr(cam, 'get_gain', original)
    clock[0] += 0.5
    assert c.update(cam, frame(40)) is None  # Extra interval leaves acquisition alone.
    clock[0] += 0.5
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['state'] == 'adjusted'
    assert s['consecutive_slow_controls'] == 0 and s['slow_control_count'] == 1
    assert cam.exposure == 6000


def test_three_consecutive_slow_reads_freeze_without_writes(clock, monkeypatch):
    cam, c = joint_controller()
    def slow_gain():
        clock[0] += 0.03
        return cam.gain
    monkeypatch.setattr(cam, 'get_gain', slow_gain)
    for count in [1, 2, 3]:
        s = c.update(cam, frame(40))
        assert s['consecutive_slow_controls'] == count
        assert s['healthy'] is (count < 3)
        clock[0] += 1.0
    assert s['state'] == 'fault' and '3 consecutive cycles' in s['reason']
    assert cam.writes == cam.exposure_writes == []
    assert c.update(cam, frame(40)) is None


def test_slow_write_mismatch_still_freezes_immediately(clock, monkeypatch):
    cam, c = joint_controller()
    def slow_wrong_set(value):
        cam.exposure = value + 2.0
        clock[0] += 0.03
    monkeypatch.setattr(cam, 'set_exposure_time', slow_wrong_set)
    s = c.update(cam, frame(40))
    assert not s['healthy'] and 'differs from request' in s['reason']
    assert s['slow_control_count'] == 0


def test_joint_upper_limit_clips_final_step_to_sdk_capability(clock):
    cam, c = joint_controller(exposure=14000, exposure_bounds=(23, 14500))
    s = c.update(cam, frame(40))
    assert s['healthy'] and s['actual_exposure_us'] == 14500
    assert s['effective_exposure_max_us'] == 14500
    clock[0] += 0.5
    s = c.update(cam, frame(40))
    assert s['last_control'] == 'gain' and cam.gain == 7
