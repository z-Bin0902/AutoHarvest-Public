"""Narrow contracts for optional gain control on the acquisition path."""
from collections import deque
import threading
from types import SimpleNamespace

import pytest
from builtin_interfaces.msg import Time
from hikrobot_ct020_interfaces.msg import FrameTriggerAssociation
from hikrobot_ct020_driver import driver_node
from hikrobot_ct020_driver.driver_node import Ct020DriverNode


def _node():
    node = object.__new__(Ct020DriverNode)
    node._stop = threading.Event()
    node._stats_lock = threading.Lock()
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = False
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._trigger_ready = True
    node.trigger_mode = 'line0'
    node.association_timeout_s = 0.5
    node.association_ambiguity_s = 0.005
    node._last_leader_system_timestamp_ns = 0
    node._last_leader_monotonic_ns = 0
    node._n_leader_timestamp_valid = 0
    node._n_leader_timestamp_invalid = 0
    node._leader_to_pop_window = deque(maxlen=32)
    node._leader_timestamp_last_reason = ''
    node._last_buffer_pop_mono_ns = None
    node._pop_interarrival_max_ns = 0
    node._awaiting_triggered_buffer = False
    node._t_pop_sum = 0.0
    node._n_pop = 0
    node._t_prepare_sum = 0.0
    node._t_prepare_max = 0.0
    node._n_prepare_timed = 0
    node._n_bad = 0
    node._bad_status = {}
    node._auto_gain_control = None
    node._auto_gain_log_key = None
    node.get_logger = lambda: SimpleNamespace(
        info=lambda unused: None, warn=lambda unused: None)
    return node


def _buffer(status=None):
    if status is None:
        status = driver_node.Aravis.BufferStatus.SUCCESS
    return SimpleNamespace(
        get_system_timestamp=lambda: 0,
        get_status=lambda: status,
        get_image_width=lambda: 2,
        get_image_height=lambda: 2,
        get_data=lambda: bytes([20, 40, 60, 80]))


def test_control_runs_after_buffer_recycle_without_association_lock(monkeypatch):
    node = _node()
    buffer = _buffer()
    image = object()
    camera = object()
    recycled = []
    node._publish = lambda *args: image
    stream = SimpleNamespace(
        timeout_pop_buffer=lambda unused: buffer,
        push_buffer=recycled.append)
    calls = []

    def update(cam, msg, frame_monotonic_s):
        assert recycled == [buffer]
        assert node._assoc_lock.acquire(blocking=False)
        node._assoc_lock.release()
        calls.append((cam, msg, frame_monotonic_s))
        node._stop.set()
        return None

    node._auto_gain_control = SimpleNamespace(update=update)
    monkeypatch.setattr(driver_node, '_sample_clock_pair',
                        lambda: (10_000_000_000, 4_000_000_000))
    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)
    node._pump(stream, camera)
    assert calls == [(camera, image, 4.0)]
    assert node._n_pop == 1


@pytest.mark.parametrize('bad_buffer', [False, True])
def test_ineligible_frames_recycled_without_control(monkeypatch, bad_buffer):
    node = _node()
    buffer = _buffer(-123 if bad_buffer else None)
    published = []
    associated = []
    controlled = []
    recycled = []
    node._publish = lambda *args: published.append(args)
    node._associate_buffer = lambda *args: associated.append(args)
    node._apply_auto_gain = lambda *args: controlled.append(args)

    def recycle(buf):
        recycled.append(buf)
        node._stop.set()

    stream = SimpleNamespace(
        timeout_pop_buffer=lambda unused: buffer, push_buffer=recycle)
    monkeypatch.setattr(driver_node, '_sample_clock_pair',
                        lambda: (10_000_000_000, 4_000_000_000))
    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)
    node._pump(stream, object())
    assert recycled == [buffer]
    assert controlled == []
    assert len(published) == (0 if bad_buffer else 1)
    assert len(associated) == (1 if bad_buffer else 0)


@pytest.mark.parametrize('matched', [False, True])
def test_publish_returns_only_matched_image_and_preserves_stamp(monkeypatch, matched):
    node = _node()
    node._bpp = 1
    node.encoding = 'bayer_gbrg8'
    node.frame_id = 'camera_optical_link'
    node._calib = None
    node._calib_warned = False
    node._acquisition_epoch = 3
    node._n_prepared = 0
    node.rewrite_stamp_from_trigger = True
    node._reserve_publication_slot = lambda: True
    event = SimpleNamespace(
        sequence=42,
        header=SimpleNamespace(stamp=Time(sec=8, nanosec=123))) if matched else None
    node._associate_buffer = lambda *args: event
    committed = []

    def commit(item):
        committed.append(item)
        return True

    node._commit_publication = commit
    monkeypatch.setattr(driver_node.ci, 'to_msg',
                        lambda *args: SimpleNamespace(header=None))
    result = node._publish(_buffer(), 10_000_000_456, 4_000_000_000)
    assert len(committed) == 1
    item = committed[0]
    assert item.unassociated is (not matched)
    assert result is (item.image if matched else None)
    assert item.trigger_sequence == (42 if matched else 0)
    assert item.acquisition_epoch == 3
    assert item.camera_info.header is item.image.header
    stamp = item.image.header.stamp
    assert (stamp.sec, stamp.nanosec) == ((8, 123) if matched else (10, 456))
    assert bytes(item.image.data) == bytes([20, 40, 60, 80])


@pytest.mark.parametrize('reason', ['not_ready', 'resync', 'fault', 'stopping'])
def test_control_skips_unsafe_association_or_shutdown(reason):
    node = _node()
    calls = []
    node._auto_gain_control = SimpleNamespace(update=lambda *a, **k: calls.append(a))
    if reason == 'not_ready':
        node._trigger_ready = False
    elif reason == 'resync':
        node._association_state = FrameTriggerAssociation.STATE_RESYNC
    elif reason == 'fault':
        node._association_fault_latched = True
    else:
        node._stop.set()
    node._apply_auto_gain(object(), object(), 4_000_000_000)
    assert calls == []


def test_fixed_mode_does_not_construct_controller_or_touch_camera(monkeypatch):
    node = _node()
    node.software_auto_gain = False

    def forbidden(*args, **kwargs):
        raise AssertionError('fixed mode must not attach a controller')

    monkeypatch.setattr(driver_node, 'AutoGainController', forbidden)
    camera = object()
    node._initialize_auto_gain(camera)
    node._apply_auto_gain(camera, object(), 4_000_000_000)
    assert node._auto_gain_control is None
