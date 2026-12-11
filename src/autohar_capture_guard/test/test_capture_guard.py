from types import SimpleNamespace
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from diagnostic_msgs.msg import DiagnosticStatus
from hikrobot_ct020_interfaces.msg import FrameTriggerAssociation

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from autohar_capture_guard import capture_guard  # noqa: E402


def _stamp(value=1):
    return SimpleNamespace(sec=value, nanosec=0)


def _association(status, sequence, frame_id, matched, state=None):
    if state is None:
        state = (FrameTriggerAssociation.STATE_LOCKED
                 if matched else FrameTriggerAssociation.STATE_DESYNC)
    return SimpleNamespace(
        status=status,
        matched=matched,
        header_rewritten=matched,
        association_state=state,
        source_valid=True,
        trigger_time_valid=True,
        trigger_release_succeeded=True,
        frame_id_valid=frame_id > 0,
        frame_id_contiguous=matched,
        trigger_sequence=sequence,
        camera_frame_id=frame_id,
        acquisition_epoch=1,
        trigger_session_id='session-1',
        detail='test evidence',
        header=SimpleNamespace(stamp=_stamp()),
        trigger_stamp=_stamp(),
        trigger_monotonic_ns=100,
    )


def _unassociated_association(frame_id):
    receive_stamp = _stamp(2)
    return SimpleNamespace(
        status=FrameTriggerAssociation.STATUS_FRAME_WITHOUT_TRIGGER,
        matched=False,
        header_rewritten=False,
        association_state=FrameTriggerAssociation.STATE_DESYNC,
        source_valid=False,
        trigger_time_valid=False,
        trigger_release_succeeded=False,
        frame_id_valid=True,
        frame_id_contiguous=True,
        trigger_sequence=0,
        camera_frame_id=frame_id,
        acquisition_epoch=1,
        trigger_session_id='',
        detail='no pending trigger',
        header=SimpleNamespace(stamp=receive_stamp),
        trigger_stamp=_stamp(0),
        receive_stamp=receive_stamp,
        trigger_monotonic_ns=0,
        receive_monotonic_ns=200,
        decision_monotonic_ns=201,
        receive_latency_ns=0,
        aravis_buffer_status=0,
    )


def _guard_for_association_test():
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.last_association_receive_ns = None
    guard.associations = 0
    guard.last_association_sequence = 214
    guard.last_camera_frame_id = 261
    guard.association_continuity_tainted = False
    guard.association_acquisition_epoch = 1
    guard.acquisition_epoch = 1
    guard.session_id = 'session-1'
    guard.matched = 0
    guard.events = 216
    guard.recoverable_camera_gaps = 0
    guard.recoverable_camera_schedule_gaps = 0
    guard.unassociated_camera_frames = 0
    guard.camera_gap_consecutive = 0
    guard.camera_gap_max_consecutive = 0
    guard.resync_matched_frames = 0
    guard.excluded_camera_sequences = []
    guard.unassociated_camera_frame_ids = []
    guard.excluded_camera_sequences_truncated = 0
    guard.unassociated_camera_frame_ids_truncated = 0
    guard.pending_associations = {}
    guard.faults = []
    guard._fault = guard.faults.append
    guard._pair_evidence = lambda unused_key: None
    return guard


def _trigger(sequence, schedule_slot, missed_schedule_slots):
    edge_monotonic_ns = time.monotonic_ns()
    header_stamp_ns = time.time_ns()
    schedule_error_ns = 1_000
    scheduled_monotonic_ns = edge_monotonic_ns - schedule_error_ns
    scheduled_stamp_ns = header_stamp_ns - schedule_error_ns
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(
            sec=header_stamp_ns // 1_000_000_000,
            nanosec=header_stamp_ns % 1_000_000_000)),
        scheduled_stamp=SimpleNamespace(
            sec=scheduled_stamp_ns // 1_000_000_000,
            nanosec=scheduled_stamp_ns % 1_000_000_000),
        session_id='session-1',
        sequence=sequence,
        schedule_slot=schedule_slot,
        scheduled_monotonic_ns=scheduled_monotonic_ns,
        edge_monotonic_ns=edge_monotonic_ns,
        schedule_error_ns=schedule_error_ns,
        set_call_duration_ns=500,
        software_timestamp_uncertainty_ns=500,
        gpio_chip='gpiochip1',
        gpio_line=9,
        active_value=1,
        idle_value=0,
        missed_schedule_slots=missed_schedule_slots,
        release_succeeded=True,
        line_low_confirmed=True,
        realtime_step_detected=False,
    )


def _guard_for_trigger_test():
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.args = SimpleNamespace(
        max_sensor_age_s=1.0,
        gpio_chip='gpiochip1',
        gpio_line=9,
        max_lateness_us=10_000,
        imu_timeout_s=1.0,
        gnss_nav_timeout_s=1.0,
        gnss_rmc_timeout_s=2.5,
    )
    guard.capture_started = False
    guard.lidar_time_fresh_locked = True
    guard.capture_started_monotonic_ns = None
    guard.last_trigger_receive_ns = None
    guard.events = 0
    guard.trigger_times = capture_guard.deque(maxlen=100)
    guard.camera_stamps = capture_guard.deque(maxlen=100)
    guard.last_trigger_stamp_ns = None
    guard.last_trigger_edge_monotonic_ns = None
    guard.session_id = ''
    guard.last_trigger_sequence = None
    guard.last_trigger_schedule_slot = None
    guard.last_trigger_missed_schedule_slots = 0
    guard.recoverable_camera_gaps = 0
    guard.recoverable_camera_schedule_gaps = 0
    guard.camera_gap_consecutive = 0
    guard.camera_gap_max_consecutive = 0
    guard.excluded_camera_schedule_slots = []
    guard.excluded_camera_schedule_slots_truncated = 0
    guard.pending_events = {}
    guard.pending_associations = {}
    guard.faults = []
    guard._fault = guard.faults.append
    now_ns = time.monotonic_ns()
    guard.imu_messages = 2
    guard.gnss_nav_messages = 2
    guard.gnss_rmc_messages = 1
    guard.gnss_raw_chunks = 1
    guard.gnss_timing = {
        label: {'delivery_backlog': False}
        for label in ('GNSS NAV', 'GNSS RMC')}
    guard.last_imu_receive_ns = now_ns
    guard.last_gnss_nav_receive_ns = now_ns
    guard.last_gnss_rmc_receive_ns = now_ns
    guard.last_gnss_raw_receive_ns = now_ns
    guard.imu_diag = {'serial_worker_alive': 'true'}
    guard.gnss_diag = {'nav_worker_alive': 'true'}
    return guard


def test_one_authenticated_schedule_gap_is_bounded_and_not_recounted():
    guard = _guard_for_trigger_test()
    guard._on_trigger(_trigger(2187, 2187, 0))
    guard._on_trigger(_trigger(2188, 2189, 1))
    guard._on_trigger(_trigger(2189, 2190, 1))

    assert guard.faults == []
    assert guard.recoverable_camera_schedule_gaps == 1
    assert guard.excluded_camera_schedule_slots == [2188]
    assert guard.camera_gap_max_consecutive == 1


def test_crc_only_imu_pause_does_not_make_running_capture_unready():
    guard = _guard_for_trigger_test()
    now_ns = time.monotonic_ns()
    guard.capture_started = True
    guard.last_imu_receive_ns = now_ns - 5_000_000_000
    guard.imu_diag = {
        'serial_worker_alive': 'true',
        'serial_worker_fault': '',
        'time_fault': '',
        'crc_errors': '3',
    }

    assert not guard._aux_sensors_ready(now_ns)
    assert guard._aux_sensors_ready(
        now_ns, allow_imu_frame_gap=True)


def test_inconsistent_schedule_slot_counter_is_fatal():
    guard = _guard_for_trigger_test()
    guard._on_trigger(_trigger(1, 1, 0))
    guard._on_trigger(_trigger(2, 3, 0))

    assert any('schedule identity is inconsistent' in reason
               or 'schedule progression is inconsistent' in reason
               for reason in guard.faults)
    assert guard.recoverable_camera_schedule_gaps == 0


def test_invalid_association_does_not_corrupt_continuity_baselines():
    guard = _guard_for_association_test()

    guard._on_association(_association(
        FrameTriggerAssociation.STATUS_FRAME_WITHOUT_TRIGGER,
        sequence=0, frame_id=263, matched=False))

    assert len(guard.faults) == 1
    assert 'sequence=0 camera_frame_id=263' in guard.faults[0]
    assert guard.last_association_sequence == 214
    assert guard.last_camera_frame_id == 261
    assert guard.association_continuity_tainted is True


def test_first_valid_association_after_negative_evidence_rebases_quietly():
    guard = _guard_for_association_test()
    guard._on_association(_association(
        FrameTriggerAssociation.STATUS_FRAME_WITHOUT_TRIGGER,
        sequence=0, frame_id=263, matched=False))

    guard._on_association(_association(
        FrameTriggerAssociation.STATUS_MATCHED,
        sequence=218, frame_id=265, matched=True))

    assert len(guard.faults) == 1
    assert not any('sequence gap' in item or 'FrameID gap' in item
                   for item in guard.faults)
    assert guard.last_association_sequence == 218
    assert guard.last_camera_frame_id == 265
    assert guard.association_continuity_tainted is False
    assert guard.matched == 1


def test_strict_unassociated_frame_is_counted_without_trigger_pairing():
    guard = _guard_for_association_test()

    guard._on_association(_unassociated_association(262))

    assert guard.faults == []
    assert guard.associations == 1
    assert guard.unassociated_camera_frames == 1
    assert guard.unassociated_camera_frame_ids == [262]
    assert guard.last_camera_frame_id == 262
    assert guard.last_association_sequence == 214
    assert guard.pending_associations == {}
    assert guard.association_continuity_tainted is False
    assert guard.matched == 0


def test_one_missing_camera_response_is_isolated_and_resynchronizes():
    guard = _guard_for_association_test()

    guard._on_association(_association(
        FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT,
        sequence=215, frame_id=0, matched=False,
        state=FrameTriggerAssociation.STATE_RESYNC))
    guard._on_association(_association(
        FrameTriggerAssociation.STATUS_MATCHED,
        sequence=216, frame_id=262, matched=True,
        state=FrameTriggerAssociation.STATE_RESYNC))

    assert guard.faults == []
    assert guard.recoverable_camera_gaps == 1
    assert guard.excluded_camera_sequences == [215]
    assert guard.last_association_sequence == 216
    assert guard.last_camera_frame_id == 262
    assert guard.matched == 1
    assert guard.resync_matched_frames == 1


def test_any_number_of_recoverable_camera_gaps_is_annotated_without_fault():
    guard = _guard_for_association_test()
    guard.events = 217

    for sequence in (215, 216, 217):
        guard._on_association(_association(
            FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT,
            sequence=sequence, frame_id=0, matched=False,
            state=FrameTriggerAssociation.STATE_RESYNC))

    assert guard.faults == []
    assert guard.recoverable_camera_gaps == 3
    assert guard.camera_gap_max_consecutive == 3


def test_schedule_and_association_gaps_are_all_counted_without_fault():
    guard = _guard_for_association_test()
    guard.recoverable_camera_schedule_gaps = 1
    guard.camera_gap_consecutive = 1

    for sequence in (215, 216):
        guard._on_association(_association(
            FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT,
            sequence=sequence, frame_id=0, matched=False,
            state=FrameTriggerAssociation.STATE_RESYNC))

    assert guard.faults == []
    assert guard.recoverable_camera_schedule_gaps == 1
    assert guard.recoverable_camera_gaps == 2
    assert guard.camera_gap_max_consecutive == 3


def test_runtime_fault_is_annotated_without_creating_stop_fault(tmp_path):
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.capture_started = True
    guard.runtime_annotations = []
    guard.faults = []
    guard.fault_path = tmp_path / 'guard.fault'
    guard._write_status = lambda: None
    errors = []
    guard.get_logger = lambda: SimpleNamespace(error=errors.append)

    guard._fault('camera stream temporarily unavailable')

    assert guard.faults == []
    assert guard.runtime_annotations == [
        'camera stream temporarily unavailable']
    assert not guard.fault_path.exists()
    assert any('capture continues' in item for item in errors)


def test_lidar_missing_period_inference_tolerates_jitter():
    assert capture_guard.inferred_missing_frames(
        1_000_000_000, 1_102_000_000, 10.0) == 0
    assert capture_guard.inferred_missing_frames(
        1_000_000_000, 1_202_000_000, 10.0) == 1
    assert capture_guard.inferred_missing_frames(
        1_000_000_000, 1_302_000_000, 10.0) == 2


def _lidar_message(stamp_ns):
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
        sec=stamp_ns // 1_000_000_000,
        nanosec=stamp_ns % 1_000_000_000)))


def _guard_for_lidar_test():
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.args = SimpleNamespace(
        max_sensor_age_s=0.5,
        lidar_timeout_s=1.0,
        expected_camera_rate_hz=10.0,
        rate_window=50,
    )
    guard.capture_started = False
    guard.last_lidar_stamp_ns = None
    guard.last_lidar_receive_ns = None
    guard.last_lidar_signed_age_ms = None
    guard.last_lidar_age_ns = None
    guard.lidar_callback_interval_max_ms = 0.0
    guard.lidar_delivery_backlog_active = False
    guard.lidar_delivery_backlog_started_ns = None
    guard.lidar_delivery_backlog_previous_age_ns = None
    guard.lidar_delivery_backlog_events = 0
    guard.lidar_delivery_backlog_event_times = capture_guard.deque()
    guard.lidar_delivery_backlog_frames = 0
    guard.lidar_delivery_backlog_current_frames = 0
    guard.lidar_delivery_backlog_max_frames = 0
    guard.lidar_delivery_backlog_peak_age_ms = 0.0
    guard.lidar_time_fresh_locked = False
    guard.lidar_fresh_streak = 0
    guard.lidar_messages_seen = 0
    guard.startup_lidar_quarantined_frames = 0
    guard.startup_lidar_discontinuities = 0
    guard.startup_lidar_max_abs_age_ms = 0.0
    guard.lidar_frames = 0
    guard.recoverable_lidar_gaps = 0
    guard.lidar_gap_max_consecutive = 0
    guard.lidar_receive_times = capture_guard.deque(maxlen=50)
    guard.lidar_stamps = capture_guard.deque(maxlen=50)
    guard.faults = []
    guard.logs = []
    guard._fault = guard.faults.append
    guard._write_status = lambda: None
    guard.get_logger = lambda: SimpleNamespace(
        warning=lambda message: guard.logs.append(('warning', message)),
        info=lambda message: guard.logs.append(('info', message)),
    )
    return guard


def _feed_fresh_lidar_lock(guard):
    base_ns = time.time_ns() - 250_000_000
    for index in range(capture_guard.LIDAR_FRESH_LOCK_FRAMES):
        guard._on_lidar(_lidar_message(base_ns + index * 100_000_000))


def test_stale_pretrigger_lidar_frame_is_quarantined_not_faulted():
    guard = _guard_for_lidar_test()

    guard._on_lidar(_lidar_message(time.time_ns() - 600_000_000))

    assert guard.faults == []
    assert guard.lidar_messages_seen == 1
    assert guard.startup_lidar_quarantined_frames == 1
    assert guard.startup_lidar_max_abs_age_ms >= 500.0
    assert guard.lidar_frames == 0
    assert guard.lidar_fresh_streak == 0
    assert guard.lidar_time_fresh_locked is False


def test_three_consecutive_fresh_lidar_frames_lock_startup_time():
    guard = _guard_for_lidar_test()

    _feed_fresh_lidar_lock(guard)

    assert guard.faults == []
    assert guard.lidar_frames == capture_guard.LIDAR_FRESH_LOCK_FRAMES
    assert guard.lidar_fresh_streak == capture_guard.LIDAR_FRESH_LOCK_FRAMES
    assert guard.lidar_time_fresh_locked is True


def test_stale_pretrigger_frame_resets_lock_and_can_relock():
    guard = _guard_for_lidar_test()
    _feed_fresh_lidar_lock(guard)

    guard._on_lidar(_lidar_message(time.time_ns() - 600_000_000))

    assert guard.faults == []
    assert guard.lidar_time_fresh_locked is False
    assert guard.lidar_fresh_streak == 0
    assert guard.lidar_frames == 0
    _feed_fresh_lidar_lock(guard)
    assert guard.lidar_time_fresh_locked is True
    assert guard.lidar_frames == capture_guard.LIDAR_FRESH_LOCK_FRAMES


def test_pretrigger_lidar_gap_restarts_lock_without_using_gap_budget():
    guard = _guard_for_lidar_test()
    base_ns = time.time_ns() - 400_000_000
    guard._on_lidar(_lidar_message(base_ns))

    guard._on_lidar(_lidar_message(base_ns + 300_000_000))

    assert guard.faults == []
    assert guard.startup_lidar_discontinuities == 1
    assert guard.recoverable_lidar_gaps == 0
    assert guard.lidar_frames == 1
    assert guard.lidar_fresh_streak == 1
    assert guard.lidar_time_fresh_locked is False


def test_future_lidar_frame_remains_fatal_after_capture_starts():
    guard = _guard_for_lidar_test()
    _feed_fresh_lidar_lock(guard)
    guard.capture_started = True

    guard._on_lidar(_lidar_message(time.time_ns() + 600_000_000))

    assert any('in the future relative to CLOCK_REALTIME' in reason
               for reason in guard.faults)


def _runtime_lidar_guard(previous_stamp_ns, previous_receive_ns,
                         previous_age_ns):
    guard = _guard_for_lidar_test()
    guard.capture_started = True
    guard.lidar_time_fresh_locked = True
    guard.last_lidar_stamp_ns = previous_stamp_ns
    guard.last_lidar_receive_ns = previous_receive_ns
    guard.last_lidar_age_ns = previous_age_ns
    guard.last_lidar_signed_age_ms = previous_age_ns / 1e6
    guard.lidar_frames = 100
    return guard


def _set_clock_samples(monkeypatch, realtime_samples, monotonic_samples):
    realtime = iter(realtime_samples)
    monotonic = iter(monotonic_samples)
    monkeypatch.setattr(capture_guard.time, 'time_ns', lambda: next(realtime))
    monkeypatch.setattr(
        capture_guard.time, 'monotonic_ns', lambda: next(monotonic))


def test_single_late_callback_catches_up_without_clock_fault(monkeypatch):
    current_stamp_ns = 9_458_000_000
    guard = _runtime_lidar_guard(
        current_stamp_ns - 100_000_000, 1_000_000_000, 110_000_000)
    _set_clock_samples(
        monkeypatch,
        [10_000_000_000, 10_001_000_000],
        [1_532_000_000, 1_533_000_000])

    guard._on_lidar(_lidar_message(current_stamp_ns))
    assert guard.faults == []
    assert guard.lidar_delivery_backlog_active is True
    guard._on_lidar(_lidar_message(current_stamp_ns + 100_000_000))

    assert guard.faults == []
    assert guard.lidar_delivery_backlog_active is False
    assert guard.lidar_delivery_backlog_events == 1
    assert guard.lidar_delivery_backlog_frames == 2
    assert guard.lidar_delivery_backlog_peak_age_ms == 542.0


def test_multiple_queued_lidar_callbacks_must_monotonically_catch_up(
        monkeypatch):
    current_stamp_ns = 9_258_000_000
    guard = _runtime_lidar_guard(
        current_stamp_ns - 100_000_000, 1_000_000_000, 110_000_000)
    _set_clock_samples(
        monkeypatch,
        [10_000_000_000, 10_001_000_000, 10_002_000_000,
         10_003_000_000],
        [1_732_000_000, 1_733_000_000, 1_734_000_000,
         1_735_000_000])

    for index in range(4):
        guard._on_lidar(_lidar_message(
            current_stamp_ns + index * 100_000_000))

    assert guard.faults == []
    assert guard.lidar_delivery_backlog_active is False
    assert guard.lidar_delivery_backlog_max_frames == 4


def test_persistently_stale_lidar_stamp_faults_on_next_frame(monkeypatch):
    current_stamp_ns = 9_458_000_000
    guard = _runtime_lidar_guard(
        current_stamp_ns - 100_000_000, 1_000_000_000, 110_000_000)
    _set_clock_samples(
        monkeypatch,
        [10_000_000_000, 10_100_000_000],
        [1_532_000_000, 1_632_000_000])

    guard._on_lidar(_lidar_message(current_stamp_ns))
    guard._on_lidar(_lidar_message(current_stamp_ns + 100_000_000))

    assert any('remains stale without callback-backlog catch-up' in reason
               for reason in guard.faults)


def test_stale_lidar_without_callback_delay_evidence_is_immediately_fatal(
        monkeypatch):
    current_stamp_ns = 9_458_000_000
    guard = _runtime_lidar_guard(
        current_stamp_ns - 100_000_000, 1_432_000_000, 542_000_000)
    _set_clock_samples(
        monkeypatch, [10_000_000_000], [1_532_000_000])

    guard._on_lidar(_lidar_message(current_stamp_ns))

    assert any('stale without callback-backlog evidence' in reason
               for reason in guard.faults)


def test_lidar_backlog_recovery_is_bounded_by_qos_depth(monkeypatch):
    current_stamp_ns = 8_500_000_000
    guard = _runtime_lidar_guard(
        current_stamp_ns - 100_000_000, 1_000_000_000, 100_000_000)
    count = capture_guard.LIDAR_QOS_DEPTH + 1
    _set_clock_samples(
        monkeypatch,
        [10_000_000_000 + index * 1_000_000 for index in range(count)],
        [2_500_000_000 + index * 1_000_000 for index in range(count)])

    for index in range(count):
        guard._on_lidar(_lidar_message(
            current_stamp_ns + index * 100_000_000))

    assert any('exceed QoS depth' in reason for reason in guard.faults)


def test_async_status_writer_coalesces_without_blocking_submit(
        tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    real_atomic_write = capture_guard.atomic_write_json

    def delayed_write(path, payload):
        started.set()
        assert release.wait(2.0)
        real_atomic_write(path, payload)

    monkeypatch.setattr(capture_guard, 'atomic_write_json', delayed_write)
    status_path = tmp_path / 'health.json'
    writer = capture_guard.AsyncStatusWriter(status_path)
    try:
        writer.submit({'value': 1})
        assert started.wait(1.0)
        latest = writer.submit({'value': 2})
        release.set()
        writer.wait(latest)
    finally:
        writer.close()

    assert json.loads(status_path.read_text()) == {'value': 2}


def test_trigger_without_lidar_freshness_lock_is_fatal():
    guard = _guard_for_trigger_test()
    guard.lidar_time_fresh_locked = False

    guard._on_trigger(_trigger(1, 1, 0))

    assert any('without LiDAR time freshness lock' in reason
               for reason in guard.faults)


def test_first_association_gets_full_startup_timeout():
    start_ns = 10_000_000_000
    timeout_ns = 3_000_000_000

    assert capture_guard.receive_stream_timed_out(
        start_ns + timeout_ns, None, start_ns, timeout_ns) is False
    assert capture_guard.receive_stream_timed_out(
        start_ns + timeout_ns + 1, None, start_ns, timeout_ns) is True


def test_association_timeout_uses_last_receive_after_first_sample():
    start_ns = 10_000_000_000
    last_receive_ns = 12_000_000_000
    timeout_ns = 3_000_000_000

    assert capture_guard.receive_stream_timed_out(
        last_receive_ns + timeout_ns, last_receive_ns,
        start_ns, timeout_ns) is False
    assert capture_guard.receive_stream_timed_out(
        last_receive_ns + timeout_ns + 1, last_receive_ns,
        start_ns, timeout_ns) is True


def test_rclerror_is_expected_only_after_stop_and_context_shutdown():
    assert capture_guard.expected_rcl_context_shutdown(
        stop_requested=True, context_ok=False) is True
    assert capture_guard.expected_rcl_context_shutdown(
        stop_requested=False, context_ok=False) is False
    assert capture_guard.expected_rcl_context_shutdown(
        stop_requested=True, context_ok=True) is False


def test_expected_socket_buffer_arg_is_bounded():
    required = [
        '--status-file', '/tmp/status',
        '--fault-file', '/tmp/fault',
        '--stop-file', '/tmp/stop',
    ]
    args = capture_guard.parse_args(required + [
        '--expected-aravis-socket-buffer-bytes', '8388608',
        '--expected-camera-packet-size', '0',
        '--expected-minimum-camera-packet-size', '7000'])
    assert args.expected_aravis_socket_buffer_bytes == 8388608
    assert args.expected_camera_packet_size == 0
    assert args.expected_minimum_camera_packet_size == 7000


def _diagnostic(name, values):
    return SimpleNamespace(
        name=name,
        values=[SimpleNamespace(key=key, value=str(value))
                for key, value in values.items()],
        level=DiagnosticStatus.OK,
        message='test diagnostic')


def _guard_for_diagnostic_test(tmp_path):
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.args = SimpleNamespace(
        expected_cpu_affinity=7,
        expected_publish_queue_depth=16,
        expected_camera_rmw='rmw_fastrtps_cpp',
        expected_camera_publication_mode='ASYNCHRONOUS',
        expected_fastdds_use_qos_from_xml='0',
        expected_aravis_socket_buffer_bytes=8388608,
        expected_camera_packet_size=0,
        expected_minimum_camera_packet_size=7000,
    )
    guard.stop_file = tmp_path / 'stop'
    guard.capture_started = True
    guard.last_trigger_diag_receive_ns = None
    guard.last_camera_diag_receive_ns = None
    guard.trigger_diag = {}
    guard.camera_diag = {}
    guard.acquisition_epoch = None
    guard.association_acquisition_epoch = None
    guard.recoverable_camera_schedule_gaps = 0
    guard.faults = []
    guard._fault = guard.faults.append
    return guard


def _camera_values():
    values = {key: '0' for key in capture_guard.ZERO_CAMERA_KEYS}
    values.update({
        'publish_queue_capacity': '16',
        'publisher_worker_alive': 'true',
        'rmw_implementation_env': 'rmw_fastrtps_cpp',
        'fastdds_publication_mode': 'ASYNCHRONOUS',
        'fastdds_use_qos_from_xml': '0',
        'aravis_socket_buffer_mode': 'fixed',
        'aravis_socket_buffer_requested_bytes': '8388608',
        'aravis_socket_buffer_configured_bytes': '8388608',
        'gv_packet_size_requested_bytes': '0',
        'gv_packet_size_minimum_bytes': '7000',
        'gv_packet_size_configured_bytes': '8000',
        'recoverable_gap_max_consecutive_limit': '2',
        'recoverable_gap_max_per_window': '2',
        'recoverable_gap_window_s': '60.0',
        'recoverable_gap_ratio_denominator': '2000',
        'resync_required_matches': '3',
        'association_fault_latched': 'false',
        'dropped_triggers': '0',
        'recoverable_camera_gaps': '0',
        'recoverable_gap_max_consecutive_observed': '0',
        'publish_pipeline_fatal': '',
        'prepared_frames': '4',
        'enqueued_frames': '4',
        'published_pairs': '4',
        'acquisition_epoch': '1',
    })
    return values


def test_camera_diagnostic_enforces_configured_socket_buffer(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    values = _camera_values()

    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('ct020_camera_driver', values)]))
    assert guard.faults == []

    values['aravis_socket_buffer_configured_bytes'] = '4194304'
    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('ct020_camera_driver', values)]))
    assert any('aravis_socket_buffer_configured_bytes=4194304' in reason
               for reason in guard.faults)


def test_camera_diagnostic_enforces_minimum_gvsp_packet_size(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    values = _camera_values()
    values['gv_packet_size_configured_bytes'] = '1400'

    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('ct020_camera_driver', values)]))

    assert any('GVSP packet-size readback 1400 is below 7000' in reason
               for reason in guard.faults)


def test_running_trigger_diagnostic_rejects_inhibit_latch(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    values = {key: '0' for key in capture_guard.ZERO_TRIGGER_KEYS}
    values.update({
        'missed_schedule_slots': '0',
        'enabled': 'true',
        'camera_ready': 'true',
        'effective_camera_ready': 'true',
        'gpio_claimed': 'true',
        'worker_exited': 'false',
        'trigger_inhibit_latched': 'true',
        'fatal_error': '',
        'cpu_affinity_requested': '7',
        'cpu_affinity_applied': '7',
        'arm_count': '1',
    })

    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('ct020_gpio_trigger', values)]))

    assert any('trigger_inhibit_latched=true expected false' in reason
               for reason in guard.faults)


def test_safe_stop_diagnostic_does_not_hide_original_fault(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    guard.faults.append('original root fault')
    values = {key: '0' for key in capture_guard.ZERO_TRIGGER_KEYS}
    values.update({
        'missed_schedule_slots': '0',
        'enabled': 'false',
        'camera_ready': 'false',
        'effective_camera_ready': 'false',
        'gpio_claimed': 'true',
        'worker_exited': 'true',
        'trigger_inhibit_latched': 'true',
        'fatal_error': '',
    })

    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('ct020_gpio_trigger', values)]))

    assert guard.faults == ['original root fault']


def test_quality_state_reports_faults_before_gap_classification():
    guard = SimpleNamespace(
        faults=['root fault'],
        recoverable_camera_gaps=0,
        recoverable_camera_schedule_gaps=1,
        recoverable_lidar_gaps=0,
        recoverable_imu_gaps=0,
        imu_diag={},
    )
    assert capture_guard.CaptureGuard._quality_state(guard) == 'INVALID'


def test_quality_state_reports_runtime_annotations_as_gaps():
    guard = SimpleNamespace(
        faults=[],
        runtime_annotations=['GNSS NAV data stream timed out'],
        recoverable_camera_gaps=0,
        recoverable_camera_schedule_gaps=0,
        recoverable_lidar_gaps=0,
        recoverable_imu_gaps=0,
        imu_diag={},
    )
    assert (capture_guard.CaptureGuard._quality_state(guard)
            == 'VALIDATED_WITH_GAPS')


def test_imu_forward_gap_is_recorded_without_stopping_capture():
    guard = object.__new__(capture_guard.CaptureGuard)
    guard.args = SimpleNamespace(imu_max_gap_s=0.003)
    guard.imu_messages = 0
    guard.last_imu_receive_ns = None
    guard.last_imu_stamp_ns = None
    guard.imu_stamps = capture_guard.deque(maxlen=100)
    guard.recoverable_imu_gaps = 0
    guard.recoverable_imu_missing_samples = 0
    guard.recoverable_imu_max_gap_s = 0.0
    guard.faults = []
    guard._fault = guard.faults.append
    guard._check_source_age = lambda unused_name, unused_stamp: None
    warnings = []
    guard.get_logger = lambda: SimpleNamespace(warning=warnings.append)

    def imu(stamp_ns):
        stamp = SimpleNamespace(
            sec=stamp_ns // 1_000_000_000,
            nanosec=stamp_ns % 1_000_000_000)
        vector = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        return SimpleNamespace(
            header=SimpleNamespace(stamp=stamp),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            angular_velocity=vector,
            linear_acceleration=vector)

    guard._on_imu(imu(1_000_000_000))
    guard._on_imu(imu(1_017_995_000))

    assert guard.faults == []
    assert guard.recoverable_imu_gaps == 1
    assert guard.recoverable_imu_missing_samples == 8
    assert guard.recoverable_imu_max_gap_s == 0.017995
    assert warnings


def test_imu_crc_diagnostic_marks_gaps_without_fault(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    guard.last_imu_diag_receive_ns = None
    guard.imu_diag = {}
    values = {
        'crc_errors': '1',
        'decode_errors': '0',
        'dropped_total': '0',
        'time_fault_dropped': '0',
        'stamp_source': 'system_time',
        'relative_time_calibrated': 'true',
        'serial_worker_alive': 'true',
        'serial_worker_fault': '',
        'time_fault': '',
        'serial_stale_basis': 'raw_serial_bytes',
        'crc_discard_policy': 'drop_bad_frame_continue',
        'device_time_gap_policy': 'record_forward_gap_continue',
    }

    diagnostic = _diagnostic('hi14_imu_driver', values)
    diagnostic.level = DiagnosticStatus.WARN
    guard._on_diagnostics(SimpleNamespace(status=[diagnostic]))

    assert guard.faults == []



def _recovered_imu_values():
    # Saved 20261110T061750Z_harvest_65592 evidence: 265990 us device gap,
    # 41 discarded decoded samples, then one completed re-anchor.
    return {
        'crc_errors': '8', 'decode_errors': '0', 'dropped_total': '0',
        'time_fault_dropped': '41', 'device_time_gap_dropped': '41',
        'time_fault_reanchors': '1', 'time_fault_reanchors_armed': '1',
        'device_time_reset_events': '0', 'device_time_duplicate_events': '0',
        'host_clock_sample_faults': '0',
        'time_fault_policy': 'drop_batch_reanchor_continue',
        'stamp_source': 'system_time', 'relative_time_calibrated': 'true',
        'serial_worker_alive': 'true', 'serial_worker_fault': '',
        'time_fault': '', 'serial_stale_basis': 'raw_serial_bytes',
        'crc_discard_policy': 'drop_bad_frame_continue',
        'device_time_gap_policy': 'record_forward_gap_continue',
    }


def _imu_startup_guard(tmp_path):
    guard = _guard_for_diagnostic_test(tmp_path)
    guard.capture_started = False
    guard.imu_diag = {}
    guard.recoverable_camera_gaps = 0
    guard.recoverable_lidar_gaps = 0
    guard.recoverable_imu_gaps = 0
    warnings = []
    guard.get_logger = lambda: SimpleNamespace(warning=warnings.append)
    return guard, warnings


def test_recovered_imu_gap_does_not_latch_startup_fault(tmp_path):
    guard, warnings = _imu_startup_guard(tmp_path)
    values = _recovered_imu_values()
    values['crc_errors'] = '0'  # Drop history alone must mark data incomplete.
    diagnostic = _diagnostic('hi14_imu_driver', values)
    diagnostic.level = DiagnosticStatus.WARN
    for _ in range(2):
        guard._on_diagnostics(SimpleNamespace(status=[diagnostic]))

    assert guard.faults == []
    assert guard.imu_diag['time_fault_dropped'] == '41'
    assert guard._quality_state() == 'VALIDATED_WITH_GAPS'
    assert len(warnings) == 1
    assert '41 discarded' in warnings[0]


@pytest.mark.parametrize('key,value', [
    ('time_fault_dropped', '-1'),
    ('time_fault_dropped', 'bad'),
    ('time_fault_dropped', None),
    ('device_time_gap_dropped', '40'),
    ('time_fault_reanchors', '0'),
    ('time_fault_reanchors', 'bad'),
    ('time_fault_reanchors', None),
    ('time_fault_reanchors_armed', '2'),
    ('device_time_reset_events', '1'),
    ('device_time_duplicate_events', '1'),
    ('host_clock_sample_faults', '1'),
    ('time_fault_policy', 'unknown'),
    ('time_fault', 'active timestamp fault'),
    ('serial_worker_alive', 'false'),
    ('serial_worker_fault', 'serial disconnected'),
    ('decode_errors', '1'),
    ('dropped_total', '1'),
])
def test_imu_recovery_never_hides_other_startup_faults(tmp_path, key, value):
    guard, _ = _imu_startup_guard(tmp_path)
    values = _recovered_imu_values()
    if value is None:
        del values[key]
    else:
        values[key] = value
    guard._on_diagnostics(SimpleNamespace(
        status=[_diagnostic('hi14_imu_driver', values)]))

    assert guard.faults
    assert guard._quality_state() == 'INVALID'


def test_imu_error_status_is_still_rejected_after_recovery(tmp_path):
    guard, _ = _imu_startup_guard(tmp_path)
    diagnostic = _diagnostic('hi14_imu_driver', _recovered_imu_values())
    diagnostic.level = DiagnosticStatus.ERROR
    guard._on_diagnostics(SimpleNamespace(status=[diagnostic]))
    assert any('reported ERROR' in reason for reason in guard.faults)


def test_recovered_imu_counter_cannot_bypass_startup_freshness(tmp_path):
    guard = _guard_for_clean_shutdown(tmp_path)
    guard.imu_diag = _recovered_imu_values()
    now_ns = time.monotonic_ns()
    assert guard._aux_sensors_ready(now_ns)
    guard.last_imu_receive_ns = now_ns - 11_000_000_000
    assert not guard._aux_sensors_ready(now_ns)


def _guard_for_clean_shutdown(tmp_path):
    guard = object.__new__(capture_guard.CaptureGuard)
    now_ns = time.monotonic_ns()
    guard.args = SimpleNamespace(
        diagnostic_timeout_s=10.0,
        lidar_timeout_s=10.0,
        imu_timeout_s=10.0,
        gnss_nav_timeout_s=10.0,
        gnss_rmc_timeout_s=10.0,
    )
    guard.last_trigger_diag_receive_ns = now_ns
    guard.last_camera_diag_receive_ns = now_ns
    guard.last_imu_diag_receive_ns = now_ns
    guard.last_gnss_diag_receive_ns = now_ns
    guard.last_lidar_receive_ns = now_ns
    guard.last_imu_receive_ns = now_ns
    guard.last_gnss_nav_receive_ns = now_ns
    guard.last_gnss_rmc_receive_ns = now_ns
    guard.last_gnss_raw_receive_ns = now_ns
    guard.lidar_delivery_backlog_active = False
    guard.stop_file = tmp_path / 'stop'
    guard.stop_file.touch()
    guard.faults = []
    guard.capture_started = True
    guard.imu_messages = 2
    guard.gnss_nav_messages = 2
    guard.gnss_rmc_messages = 1
    guard.gnss_raw_chunks = 1
    guard.gnss_timing = {
        label: {'delivery_backlog': False}
        for label in ('GNSS NAV', 'GNSS RMC')}
    guard.events = 2
    guard.associations = 2
    guard.matched = 2
    guard.unassociated_camera_frames = 0
    guard.recoverable_camera_gaps = 0
    guard.recoverable_camera_schedule_gaps = 0
    guard.paired_evidence = 2
    guard.pending_events = {}
    guard.pending_associations = {}
    guard.trigger_diag = {
        'armed': 'false',
        'missed_schedule_slots': '0',
    }
    guard.camera_diag = {
        'prepared_frames': '2',
        'enqueued_frames': '2',
        'published_pairs': '2',
        'published_unassociated_pairs': '0',
        'unmatched_frames': '0',
        'publish_queue_depth': '0',
        'publish_queue_reserved': '0',
        'publish_inflight': 'false',
        'publisher_worker_alive': 'true',
        'publish_pipeline_fatal': '',
    }
    guard.imu_diag = {'serial_worker_alive': 'true'}
    guard.gnss_diag = {'nav_worker_alive': 'true'}
    return guard


def test_clean_shutdown_requires_explicit_empty_pipeline_fatal_key(tmp_path):
    guard = _guard_for_clean_shutdown(tmp_path)
    assert guard._compute_clean_shutdown() is True

    guard.lidar_delivery_backlog_active = True
    assert guard._compute_clean_shutdown() is False
    guard.lidar_delivery_backlog_active = False

    del guard.camera_diag['publish_pipeline_fatal']
    assert guard._compute_clean_shutdown() is False


def test_clean_shutdown_accepts_strictly_accounted_unassociated_frame(
        tmp_path):
    guard = _guard_for_clean_shutdown(tmp_path)
    guard.associations = 3
    guard.unassociated_camera_frames = 1
    guard.camera_diag.update({
        'prepared_frames': '3',
        'enqueued_frames': '3',
        'published_pairs': '3',
        'published_unassociated_pairs': '1',
        'unmatched_frames': '1',
    })

    assert guard._compute_clean_shutdown() is True
