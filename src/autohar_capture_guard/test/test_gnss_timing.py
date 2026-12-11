"""GNSS source-clock checks must not confuse DDS delivery with acquisition."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autohar_capture_guard import capture_guard  # noqa: E402

NS = 1_000_000_000
CLOCK_OFFSET = 1_000 * NS


def _stamp(ns):
    return SimpleNamespace(sec=ns // NS, nanosec=ns % NS)


def _guard(monkeypatch, now_ns=10 * NS, started=False):
    monkeypatch.setattr(capture_guard.time, 'monotonic_ns', lambda: now_ns)
    monkeypatch.setattr(capture_guard.time, 'time_ns',
                        lambda: CLOCK_OFFSET + now_ns)
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.args = SimpleNamespace(
        max_sensor_age_s=0.5, imu_timeout_s=1.0,
        gnss_nav_timeout_s=1.0, gnss_rmc_timeout_s=3.0)
    guard.capture_started = started
    guard.gnss_timing = {}
    guard.faults = []
    guard._fault = guard.faults.append
    guard.get_logger = lambda: SimpleNamespace(
        warning=lambda message: None, info=lambda message: None)
    guard._write_status = lambda: None
    guard.imu_messages = 2
    guard.last_imu_receive_ns = now_ns
    guard.imu_diag = {'serial_worker_alive': 'true'}
    guard.gnss_diag = {'nav_connected': 'true'}
    guard.gnss_nav_messages = 2
    guard.gnss_rmc_messages = 1
    guard.gnss_raw_chunks = 1
    guard.last_gnss_nav_receive_ns = now_ns
    guard.last_gnss_rmc_receive_ns = now_ns
    guard.last_gnss_raw_receive_ns = now_ns
    guard.last_gnss_nav_monotonic_ns = None
    guard.last_gnss_rmc_monotonic_ns = None
    guard.last_gnss_nav_stamp_ns = None
    guard.last_gnss_rmc_stamp_ns = None
    guard.last_gnss_raw_sequence = None
    guard.gnss_nav_stamps = deque(maxlen=100)
    guard.gnss_rmc_stamps = deque(maxlen=100)
    guard.gnss_position_types = {}
    guard.gnss_solution_statuses = {}
    return guard


def _time(guard, label, now_ns=10 * NS, delay_ns=0, offset_ns=0):
    received = now_ns - delay_ns
    guard._check_gnss_time(
        label, CLOCK_OFFSET + received + offset_ns,
        CLOCK_OFFSET + received, received, now_ns)


def _nav(received=10 * NS, stamp=None):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(
            CLOCK_OFFSET + received if stamp is None else stamp)),
        receive_realtime=_stamp(CLOCK_OFFSET + received),
        receive_monotonic_ns=received, source_time_valid=True,
        raw_packet=list(bytes.fromhex('aa44bd6c7500') + bytes(118)),
        source_device='/dev/gnss_nav', baud=460800, message_id=0x0075,
        gps_week_time_raw=0, gps_sow_s=0.0,
        antenna_setup='dual_antenna', position_type=1, satellites_used=12,
        longitude_deg=119.0, latitude_deg=32.0, ellipsoid_height_m=10.0,
        velocity_east_mps=0.0, velocity_north_mps=0.0,
        velocity_up_mps=0.0, pdop=1.0, hdop=1.0,
        ground_speed_mps=0.0, heading_deg=90.0)


def _rmc(received=10 * NS, stamp=None):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(
            CLOCK_OFFSET + received if stamp is None else stamp)),
        receive_realtime=_stamp(CLOCK_OFFSET + received),
        receive_monotonic_ns=received, source_time_valid=True,
        source_device='/dev/gnss_com2', baud=115200,
        raw_sentence='$GNRMC,example', solution_status='A',
        latitude_deg=32.0, longitude_deg=119.0,
        speed_mps=0.0, track_deg=90.0)


def test_two_point_two_second_sample_separation_is_not_clock_disagreement(
        monkeypatch):
    guard = _guard(monkeypatch)
    # The NAV callback runs now; the last RMC describes an older epoch.
    # Both source clocks agree exactly with their acquisition clocks.
    guard._on_gnss_rmc(_rmc(received=7_800_000_000))
    guard._on_gnss_nav(_nav())
    assert guard.last_gnss_nav_stamp_ns - guard.last_gnss_rmc_stamp_ns == (
        2_200_000_000)
    assert guard.faults == []
    assert not guard._aux_sensors_ready(now_ns=10 * NS)


def test_true_two_point_two_second_epoch_offset_still_faults(monkeypatch):
    guard = _guard(monkeypatch)
    guard.last_gnss_nav_stamp_ns = CLOCK_OFFSET + 10 * NS
    guard.last_gnss_rmc_stamp_ns = CLOCK_OFFSET + 7_800_000_000
    guard.last_gnss_nav_monotonic_ns = 10 * NS
    guard.last_gnss_rmc_monotonic_ns = 10 * NS
    guard._check_gnss_epoch_alignment()
    assert guard.faults


@pytest.mark.parametrize('source_offset_ns', [-600_000_000, 600_000_000])
def test_source_offset_at_acquisition_is_not_excused_by_startup(
        monkeypatch, source_offset_ns):
    guard = _guard(monkeypatch)
    _time(guard, 'GNSS RMC', delay_ns=1_334_000_000,
          offset_ns=source_offset_ns)
    assert guard.faults


def test_receive_clock_jump_still_faults(monkeypatch):
    guard = _guard(monkeypatch)
    # Source and receive REALTIME agree, but their relation to MONOTONIC
    # differs from the current host clock relation by 0.6 s.
    guard._check_gnss_time(
        'GNSS RMC', CLOCK_OFFSET + 10 * NS + 600_000_000,
        CLOCK_OFFSET + 10 * NS + 600_000_000, 10 * NS, 10 * NS)
    assert guard.faults


def test_future_acquisition_monotonic_clock_still_faults(monkeypatch):
    guard = _guard(monkeypatch)
    guard._check_gnss_time(
        'GNSS NAV', CLOCK_OFFSET + 10 * NS,
        CLOCK_OFFSET + 10 * NS, 11 * NS, 10 * NS)
    assert guard.faults


def test_startup_backlog_waits_for_fresh_gnss_without_latching(monkeypatch):
    guard = _guard(monkeypatch)
    _time(guard, 'GNSS NAV')
    _time(guard, 'GNSS RMC', delay_ns=1_334_000_000)
    assert guard.faults == []
    assert guard.gnss_timing['GNSS RMC']['source_age_s'] == 0.0
    assert guard.gnss_timing['GNSS RMC']['delivery_age_s'] == pytest.approx(1.334)
    assert guard.gnss_timing['GNSS RMC']['delivery_backlog']
    assert not guard._aux_sensors_ready(now_ns=10 * NS)
    _time(guard, 'GNSS RMC')
    assert guard._aux_sensors_ready(now_ns=10 * NS)
    assert guard.faults == []
    assert guard.gnss_timing['GNSS RMC']['delayed_messages'] == 1
    assert guard.gnss_timing['GNSS RMC']['max_delivery_age_s'] == pytest.approx(
        1.334)


def test_repeated_startup_delay_never_becomes_ready(monkeypatch):
    guard = _guard(monkeypatch)
    _time(guard, 'GNSS NAV')
    for _ in range(5):
        _time(guard, 'GNSS RMC', delay_ns=1_334_000_000)
        assert not guard._aux_sensors_ready(now_ns=10 * NS)
    assert guard.faults == []
    assert guard.gnss_timing['GNSS RMC']['delayed_messages'] == 5


def test_missing_timing_evidence_cannot_become_ready(monkeypatch):
    guard = _guard(monkeypatch)
    assert not guard._aux_sensors_ready(now_ns=10 * NS)
    _time(guard, 'GNSS NAV')
    assert not guard._aux_sensors_ready(now_ns=10 * NS)


def test_runtime_delivery_backlog_still_reaches_fault_policy(monkeypatch):
    guard = _guard(monkeypatch, started=True)
    _time(guard, 'GNSS RMC', delay_ns=1_334_000_000)
    assert guard.faults
    assert guard.gnss_timing['GNSS RMC']['delivery_backlog']


def test_callbacks_keep_acquisition_time_for_stream_timeouts(monkeypatch):
    guard = _guard(monkeypatch)
    received = 8_666_000_000
    guard._on_gnss_nav(_nav(received))
    guard._on_gnss_rmc(_rmc(received))
    guard._on_gnss_raw(SimpleNamespace(
        sequence=1, source_device='/dev/gnss_nav', baud=460800,
        data=[1], receive_monotonic_ns=received))
    assert guard.faults == []
    for field in ('last_gnss_nav_receive_ns', 'last_gnss_rmc_receive_ns',
                  'last_gnss_raw_receive_ns'):
        assert getattr(guard, field) == received
    assert capture_guard.receive_stream_timed_out(
        10 * NS, guard.last_gnss_nav_receive_ns, 1 * NS, 1 * NS)
    assert not guard._aux_sensors_ready(now_ns=10 * NS)


@pytest.mark.parametrize('kind', ['nav', 'rmc'])
def test_invalid_source_time_still_faults(monkeypatch, kind):
    guard = _guard(monkeypatch)
    msg = _nav() if kind == 'nav' else _rmc()
    msg.source_time_valid = False
    getattr(guard, '_on_gnss_' + kind)(msg)
    assert any('source time is invalid' in reason for reason in guard.faults)


@pytest.mark.parametrize('kind', ['nav', 'rmc'])
def test_nonfinite_position_still_faults(monkeypatch, kind):
    guard = _guard(monkeypatch)
    msg = _nav() if kind == 'nav' else _rmc()
    msg.latitude_deg = float('nan')
    getattr(guard, '_on_gnss_' + kind)(msg)
    assert any('non-finite' in reason for reason in guard.faults)


@pytest.mark.parametrize('kind', ['nav', 'rmc'])
def test_duplicate_source_stamp_still_faults(monkeypatch, kind):
    guard = _guard(monkeypatch)
    msg = _nav() if kind == 'nav' else _rmc()
    callback = getattr(guard, '_on_gnss_' + kind)
    callback(msg)
    assert guard.faults == []
    callback(msg)
    assert any('not strictly increasing' in reason for reason in guard.faults)
