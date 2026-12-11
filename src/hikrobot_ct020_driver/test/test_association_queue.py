from collections import deque
import threading
from types import SimpleNamespace

import pytest

from hikrobot_ct020_interfaces.msg import FrameTriggerAssociation
from hikrobot_ct020_driver import driver_node
from hikrobot_ct020_driver.driver_node import Ct020DriverNode


class _FakeStream:

    def __init__(self, responses):
        self.responses = deque(responses)
        self.pushed = []

    def timeout_pop_buffer(self, unused_timeout_us):
        return self.responses.popleft()

    def push_buffer(self, buffer):
        self.pushed.append(buffer)


class _FakeTunableStream:

    def __init__(self):
        self.properties = {}

    def set_property(self, name, value):
        self.properties[name] = value

    def get_property(self, name):
        return self.properties[name]


class _FakeLogger:

    def __init__(self):
        self.warnings = []
        self.errors = []

    def warn(self, message):
        self.warnings.append(message)

    def error(self, message):
        self.errors.append(message)


def _record(edge_monotonic_ns):
    return SimpleNamespace(
        event=SimpleNamespace(
            edge_monotonic_ns=edge_monotonic_ns,
            sequence=edge_monotonic_ns // 100_000_000 + 1),
        source_valid=True,
        time_valid=True,
        release_succeeded=True)


def _trigger_event(sequence, release_succeeded=True):
    return SimpleNamespace(
        sequence=sequence,
        session_id='session-a',
        edge_monotonic_ns=sequence * 100_000_000,
        realtime_step_detected=False,
        release_succeeded=release_succeeded,
        gpio_chip='gpiochip1', gpio_line=9,
        idle_value=0, active_value=1,
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=1, nanosec=sequence)))


def _trigger_event_node():
    node = object.__new__(Ct020DriverNode)
    node.trigger_mode = 'line0'
    node._assoc_lock = threading.Lock()
    node._assoc_cv = threading.Condition(node._assoc_lock)
    node._pending_triggers = deque()
    node._acquisition_epoch = 1
    node._trigger_callback_delay_window = deque(maxlen=32)
    node._trigger_ready = True
    node._n_dropped_triggers = 0
    node._n_source_rejects = 0
    node._n_session_conflicts = 0
    node._n_late_trigger_events = 0
    node._frame_decision_watermark_ns = 0
    node._trigger_session_id = 'session-a'
    node._last_trigger_sequence = 1
    node._n_ambiguous = 0
    node._discard_next_frame_for_resync = False
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._association_state_reason = 'test locked'
    node._n_desyncs = 0
    node._n_trigger_sequence_gaps = 0
    node._n_trigger_events = 1
    node._n_realtime_invalid = 0
    node._n_release_failures = 0
    node._awaiting_triggered_buffer = False
    node._awaiting_trigger_edge_mono_ns = 0
    node._pending_highwater = 0
    node.association_timeout_s = 0.5
    node._latency_ema_ns = 28_000_000.0
    node._latency_window = deque([28_000_000], maxlen=1024)
    node._publish_expired = lambda *args, **kwargs: None
    node._publish_event_without_frame = lambda *args, **kwargs: None
    latched = []
    node._latch_association_fault = latched.append
    return node, latched


def test_gvstream_statistics_use_packet_counter_labels():
    assert driver_node._format_stream_statistics((197, 957)) == (
        ' | stream resent=197 missing=957')


def test_generic_stream_statistics_use_buffer_counter_labels():
    assert driver_node._format_stream_statistics((543, 1, 0)) == (
        ' | stream completed=543 failures=1 underruns=0')


def test_leader_timestamp_probe_maps_realtime_delta_for_association_clock():
    probe = driver_node._validate_leader_timestamp(
        9_970_000_000, 10_000_000_000, 4_000_000_000, 500_000_000)

    assert probe.valid is True
    assert probe.monotonic_ns == 3_970_000_000
    assert probe.leader_to_pop_ns == 30_000_000
    assert 'leader timestamp mapping' in probe.reason


def test_leader_timestamp_continuity_accepts_consistent_clock_domains():
    probe = driver_node._LeaderTimestampProbe(
        True, 10_100_000_000, 4_100_000_000, 20_000_000, 'mapped')

    checked = driver_node._validate_leader_timestamp_continuity(
        probe, 10_000_000_000, 4_000_000_000, 5_000_000)

    assert checked.valid is True
    assert checked.monotonic_ns == 4_100_000_000
    assert 'continuity' in checked.reason


def test_leader_timestamp_continuity_rejects_realtime_step():
    probe = driver_node._LeaderTimestampProbe(
        True, 10_100_000_000, 4_110_000_000, 20_000_000, 'mapped')

    checked = driver_node._validate_leader_timestamp_continuity(
        probe, 10_000_000_000, 4_000_000_000, 5_000_000)

    assert checked.valid is False
    assert 'continuity changed' in checked.reason


@pytest.mark.parametrize('timestamp', [0, -1, 10_000_000_001])
def test_leader_timestamp_probe_rejects_non_plausible_values(timestamp):
    probe = driver_node._validate_leader_timestamp(
        timestamp, 10_000_000_000, 4_000_000_000, 500_000_000)

    assert probe.valid is False


def test_gvstream_uses_fixed_explicit_socket_buffer_request():
    node = object.__new__(Ct020DriverNode)
    node.socket_buffer_bytes = 8 * 1024 * 1024
    node.packet_resend = False
    node.packet_timeout_us = 40_000
    node.frame_retention_us = 200_000
    node.trigger_mode = 'line0'
    node._aravis_socket_buffer_mode = 'unconfigured'
    node._aravis_socket_buffer_size = 0
    logger = _FakeLogger()
    node.get_logger = lambda: logger
    stream = _FakeTunableStream()

    result = node._tune_stream(stream)

    assert int(stream.properties['socket-buffer']) == int(
        driver_node.Aravis.GvStreamSocketBuffer.FIXED)
    assert stream.properties['socket-buffer-size'] == 8 * 1024 * 1024
    assert node._aravis_socket_buffer_mode == 'fixed'
    assert node._aravis_socket_buffer_size == 8 * 1024 * 1024
    assert 'sockbuf=fixed/8388608B' in result


def test_line0_packet_size_contract_accepts_jumbo_auto_readback():
    assert driver_node._validate_packet_size_contract(
        0, 7000, 8000, 'line0') == 8000


def test_line0_packet_size_contract_rejects_small_readback():
    with pytest.raises(RuntimeError, match='below required minimum'):
        driver_node._validate_packet_size_contract(
            0, 7000, 1400, 'line0')


def test_fixed_packet_size_contract_rejects_readback_mismatch():
    with pytest.raises(RuntimeError, match='readback mismatch'):
        driver_node._validate_packet_size_contract(
            7000, 7000, 7200, 'line0')


def test_unmatched_frame_preserves_future_trigger():
    node = object.__new__(Ct020DriverNode)
    past = _record(90)
    future = _record(110)
    node._pending_triggers = deque([past, future])
    node._n_dropped_triggers = 0

    isolated = node._drain_pending_through_locked(100)

    assert isolated == [past]
    assert list(node._pending_triggers) == [future]
    assert node._n_dropped_triggers == 1


def test_unmatched_frame_with_only_future_trigger_drops_nothing():
    node = object.__new__(Ct020DriverNode)
    future = _record(110)
    node._pending_triggers = deque([future])
    node._n_dropped_triggers = 0

    assert node._drain_pending_through_locked(100) == []
    assert list(node._pending_triggers) == [future]
    assert node._n_dropped_triggers == 0


def _node_for_startup_quarantine(limit=8):
    node = object.__new__(Ct020DriverNode)
    node.trigger_mode = 'line0'
    node.trigger_startup_quiet_s = 0.15
    node.trigger_startup_quarantine_limit = limit
    node._stop = threading.Event()
    node._assoc_lock = threading.Lock()
    node._n_startup_quarantined_buffers = 0
    logger = _FakeLogger()
    node.get_logger = lambda: logger
    return node, logger


def test_startup_buffers_are_quarantined_before_quiet_window():
    node, logger = _node_for_startup_quarantine()
    first = object()
    second = object()
    stream = _FakeStream([first, second, None])

    node._quarantine_trigger_startup(stream)

    assert stream.pushed == [first, second]
    assert node._n_startup_quarantined_buffers == 2
    assert len(logger.warnings) == 1


def test_continuous_pretrigger_frames_fail_closed():
    node, unused_logger = _node_for_startup_quarantine(limit=2)
    stream = _FakeStream([object(), object(), object()])

    with pytest.raises(RuntimeError, match='before any approved DO3 edge'):
        node._quarantine_trigger_startup(stream)


def _locked_match_node(edges_ns, latency_ema_ns=28_000_000):
    node = object.__new__(Ct020DriverNode)
    node._assoc_lock = threading.Lock()
    node._pending_triggers = deque(_record(value) for value in edges_ns)
    node._n_dropped_triggers = 0
    node._n_desyncs = 0
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._association_state_reason = 'test locked'
    node._latency_ema_ns = float(latency_ema_ns)
    node._latency_window = deque([latency_ema_ns], maxlen=1024)
    node.association_timeout_s = 0.5
    node.association_max_latency_s = 0.5
    node.association_ambiguity_s = 0.005
    node.recoverable_gap_max_consecutive = 2
    node.recoverable_gap_max_per_window = 2
    node.recoverable_gap_window_s = 60.0
    node.recoverable_gap_ratio_denominator = 2000
    node.resync_required_matches = 3
    node._n_trigger_events = max(2, len(edges_ns))
    node._n_recoverable_camera_gaps = 0
    node._max_consecutive_recoverable_camera_gaps = 0
    node._recoverable_gap_times_ns = deque()
    node._resync_match_streak = 0
    node._n_resyncs = 0
    return node


def _association_node(edges_ns):
    node = _locked_match_node([])
    pending = []
    for sequence, edge_ns in enumerate(edges_ns, start=1):
        event = _trigger_event(sequence)
        event.edge_monotonic_ns = edge_ns
        pending.append(driver_node._PendingTrigger(event, 1, edge_ns))
    node._pending_triggers = deque(pending)
    node._acquisition_epoch = 1
    node._last_camera_frame_id = None
    node._n_frame_id_gaps = 0
    node._n_bad_associations = 0
    node._discard_next_frame_for_resync = False
    node._n_unmatched_frames = 0
    node._n_ambiguous = 0
    node._n_matched_frames = 0
    node._frame_decision_watermark_ns = 0
    node._n_leader_association_decisions = 0
    node._n_pop_association_decisions = 0
    node._last_association_decision_source = 'none'
    node.association_event_wait_s = 0.0
    node.rewrite_stamp_from_trigger = True
    node._make_association = lambda *args: SimpleNamespace(args=args)
    node._publish_association_or_fatal = lambda unused_msg: True
    node._publish_expired = lambda *args, **kwargs: None
    return node


def test_locked_match_never_skips_older_triggers_after_backlog():
    # Reproduces the field failure shape: three pending 10 Hz edges and the
    # oldest completed frame popped 211 ms after the first edge.  The old
    # greedy matcher selected the third edge because 11 ms was closest to its
    # 28 ms EMA, corrupting frame/trigger identity.
    records = [0, 100_000_000, 200_000_000]
    node = _locked_match_node(records)

    (record, expired, recoverable_missing,
     isolated, status, reason) = node._match_trigger(
        211_000_000)

    assert record is None
    assert expired == []
    assert recoverable_missing == []
    assert [item.event.edge_monotonic_ns for item in isolated] == records
    assert status == FrameTriggerAssociation.STATUS_AMBIGUOUS
    assert 'skip 2 older trigger' in reason
    assert 'completed_buffer_pop_fallback' in reason
    assert 'candidates=[' in reason
    assert node._association_state == FrameTriggerAssociation.STATE_DESYNC
    assert node._n_dropped_triggers == 3


def test_locked_oldest_candidate_still_matches_normally():
    node = _locked_match_node([100_000_000])

    (record, expired, recoverable_missing,
     isolated, status, unused_reason) = node._match_trigger(
        128_000_000)

    assert record is not None
    assert record.event.edge_monotonic_ns == 100_000_000
    assert expired == []
    assert recoverable_missing == []
    assert isolated == []
    assert status is None


def test_valid_leader_time_matches_oldest_while_delayed_pop_is_backlogged():
    # Field-failure shape: the completed buffer pops 114.7 ms after seq N,
    # after seq N+1 already fired.  Its leader packet was received 14.7 ms
    # after seq N, so the validated leader clock proves N+1 is a future edge.
    node = _locked_match_node([0, 100_000_000])
    mapped = driver_node._validate_leader_timestamp(
        10_014_672_623, 10_114_672_623, 114_672_623, 500_000_000)
    probe = driver_node._validate_leader_timestamp_continuity(
        mapped, 0, 0, 5_000_000)

    (record, expired, recoverable_missing,
     isolated, status, reason) = node._match_trigger(
        probe.monotonic_ns, 'aravis_gv_leader')

    assert probe.valid is True
    assert record.event.edge_monotonic_ns == 0
    assert expired == []
    assert recoverable_missing == []
    assert isolated == []
    assert status is None
    assert 'aravis_gv_leader' in reason
    assert [item.event.edge_monotonic_ns
            for item in node._pending_triggers] == [100_000_000]


def test_valid_leader_unique_skip_is_recoverable_camera_gap():
    node = _locked_match_node([0, 100_000_000], latency_ema_ns=11_000_000)

    (record, expired, recoverable_missing,
     isolated, status, reason) = node._match_trigger(
        124_000_000, 'aravis_gv_leader')

    assert record.event.sequence == 2
    assert expired == []
    assert [item.event.sequence for item in recoverable_missing] == [1]
    assert isolated == []
    assert status is None
    assert 'authenticated camera response gap' in reason
    assert node._association_state == FrameTriggerAssociation.STATE_RESYNC
    assert node._n_recoverable_camera_gaps == 1
    assert node._n_dropped_triggers == 1


def test_third_gap_in_sixty_seconds_remains_recoverable():
    node = _locked_match_node([0, 100_000_000], latency_ema_ns=11_000_000)
    node._recoverable_gap_times_ns.extend([80_000_000, 90_000_000])

    (record, unused_expired, recoverable_missing,
     isolated, status, reason) = node._match_trigger(
        124_000_000, 'aravis_gv_leader')

    assert record.event.sequence == 2
    assert [item.event.sequence for item in recoverable_missing] == [1]
    assert isolated == []
    assert status is None
    assert 'authenticated camera response gap' in reason
    assert node._association_state == FrameTriggerAssociation.STATE_RESYNC


def test_resync_requires_three_consecutive_unique_matches():
    node = _locked_match_node([])
    node._association_state = FrameTriggerAssociation.STATE_RESYNC

    node._advance_resync_locked('aravis_gv_leader')
    assert node._association_state == FrameTriggerAssociation.STATE_RESYNC
    node._advance_resync_locked('aravis_gv_leader')
    assert node._association_state == FrameTriggerAssociation.STATE_RESYNC
    node._advance_resync_locked('aravis_gv_leader')
    assert node._association_state == FrameTriggerAssociation.STATE_LOCKED
    assert 'relocked after 3' in node._association_state_reason


def test_associate_buffer_uses_leader_latency_not_delayed_pop_latency():
    node = _association_node([0, 100_000_000])
    probe = driver_node._LeaderTimestampProbe(
        True, 10_014_672_623, 14_672_623, 100_000_000, 'valid')
    buffer = SimpleNamespace(get_frame_id=lambda: 100)

    event = node._associate_buffer(
        buffer, 10_114_672_623, 114_672_623,
        int(driver_node.Aravis.BufferStatus.SUCCESS), True,
        probe.monotonic_ns, 'aravis_gv_leader', probe)

    assert event.sequence == 1
    assert node._latency_window[-1] == 14_672_623
    assert node._n_leader_association_decisions == 1
    assert node._n_pop_association_decisions == 0
    assert [item.event.sequence for item in node._pending_triggers] == [2]


def test_pop_fallback_latches_precise_match_reason_before_isolated_records():
    node = _association_node([0, 100_000_000])
    latched = []
    evidence = []
    expired_calls = []
    node._latch_association_fault = latched.append
    node._association_fault_evidence_for_buffer = (
        lambda *args: 'evidence:' + args[-1])
    node._record_first_association_fault_evidence = evidence.append
    node._publish_expired = (
        lambda *args, **kwargs: expired_calls.append((args, kwargs)))
    buffer = SimpleNamespace(get_frame_id=lambda: 100)

    event = node._associate_buffer(
        buffer, 10_114_672_623, 114_672_623,
        int(driver_node.Aravis.BufferStatus.SUCCESS), True,
        114_672_623, 'completed_buffer_pop_fallback', None)

    assert event is None
    assert len(latched) == 1
    assert 'skip 1 older trigger' in latched[0]
    assert evidence == ['evidence:' + latched[0]]
    assert expired_calls
    assert all(call[1]['latch_fault'] is False for call in expired_calls)


def test_association_fault_withdraws_ready_once_and_cannot_rearm():
    node = object.__new__(Ct020DriverNode)
    node._assoc_lock = threading.Lock()
    node._assoc_cv = threading.Condition(node._assoc_lock)
    node._trigger_ready = True
    node._association_fault_latched = False
    node._association_fault_reason = ''
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._association_state_reason = 'test locked'
    node._n_desyncs = 0
    node._context_ok = lambda: True
    published = []
    node.pub_trigger_ready = SimpleNamespace(
        publish=lambda msg: published.append(msg.data))
    logger = _FakeLogger()
    node.get_logger = lambda: logger

    assert node._latch_association_fault('ambiguous identity') is True
    assert node._latch_association_fault('second fault') is False

    assert node._trigger_ready is False
    assert node._association_fault_latched is True
    assert node._association_fault_reason == 'ambiguous identity'
    assert published == [False]
    with pytest.raises(RuntimeError, match='is latched'):
        node._set_trigger_ready(True)


def test_continuation_policy_annotates_fault_and_enters_resync():
    node = object.__new__(Ct020DriverNode)
    node.continue_on_runtime_faults = True
    node._assoc_lock = threading.Lock()
    node._trigger_ready = True
    node._association_fault_latched = False
    node._association_fault_reason = ''
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._association_state_reason = 'test locked'
    node._n_resyncs = 0
    node._resync_match_streak = 2
    node._latency_ema_ns = 12.0
    node._latency_window = deque([12], maxlen=4)
    logger = _FakeLogger()
    node.get_logger = lambda: logger

    assert node._latch_association_fault('ambiguous identity') is False

    assert node._trigger_ready is True
    assert node._association_fault_latched is False
    assert node._association_fault_reason == 'ambiguous identity'
    assert node._association_state == FrameTriggerAssociation.STATE_RESYNC
    assert node._resync_match_streak == 0
    assert node._latency_ema_ns is None
    assert list(node._latency_window) == []
    assert any('continuing in RESYNC' in item for item in logger.errors)


def test_trigger_sequence_gap_isolated_and_latched_with_empty_queue(
        monkeypatch):
    node, latched = _trigger_event_node()
    monkeypatch.setattr(driver_node.time, 'clock_gettime_ns',
                        lambda unused_clock: 350_000_000)

    node._on_trigger_event(_trigger_event(3))

    assert latched == ['trigger sequence gap']
    assert list(node._pending_triggers) == []
    assert node._n_trigger_sequence_gaps == 1
    assert node._n_dropped_triggers == 1
    assert node._association_state == FrameTriggerAssociation.STATE_DESYNC


def test_gpio_release_failure_latches_without_waiting_for_frame(monkeypatch):
    node, latched = _trigger_event_node()
    monkeypatch.setattr(driver_node.time, 'clock_gettime_ns',
                        lambda unused_clock: 250_000_000)

    node._on_trigger_event(_trigger_event(2, release_succeeded=False))

    assert latched == ['GPIO release failed']
    assert node._n_release_failures == 1
    assert len(node._pending_triggers) == 1


def test_successful_trigger_without_stream_buffer_latches_before_raise(
        monkeypatch):
    node = object.__new__(Ct020DriverNode)
    node._stop = threading.Event()
    node._stats_lock = threading.Lock()
    node._t_pop_sum = 0.0
    node._n_pop = 0
    node.trigger_mode = 'line0'
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = False
    node._awaiting_triggered_buffer = True
    node._awaiting_trigger_edge_mono_ns = 0
    node.trigger_stream_timeout_s = 1.0
    node._n_stream_timeout_reconnects = 0
    node._association_state = FrameTriggerAssociation.STATE_LOCKED
    node._association_state_reason = 'test locked'
    node._n_desyncs = 0
    latched = []
    node._latch_association_fault = latched.append
    stream = SimpleNamespace(timeout_pop_buffer=lambda unused_timeout: None)
    monkeypatch.setattr(driver_node.time, 'clock_gettime_ns',
                        lambda unused_clock: 1_000_000_000)
    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)

    with pytest.raises(RuntimeError, match='stream produced no buffer'):
        node._pump(stream)

    assert latched == [
        'successful trigger but no stream buffer within 1.000s']
    assert node._n_stream_timeout_reconnects == 1


def test_pump_recycles_faulting_buffer_then_stops_before_next_pop(monkeypatch):
    node = object.__new__(Ct020DriverNode)
    node._stop = threading.Event()
    node._stats_lock = threading.Lock()
    node._t_pop_sum = 0.0
    node._n_pop = 0
    node._t_prepare_sum = 0.0
    node._t_prepare_max = 0.0
    node._n_prepare_timed = 0
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = False
    node.association_timeout_s = 0.5
    node.association_ambiguity_s = 0.005
    node.frame_retention_us = 200_000
    node._last_leader_system_timestamp_ns = 0
    node._last_leader_monotonic_ns = 0
    node._n_leader_timestamp_valid = 0
    node._n_leader_timestamp_invalid = 0
    node._leader_to_pop_window = deque(maxlen=32)
    node._leader_timestamp_last_reason = ''
    node._last_buffer_pop_mono_ns = None
    node._pop_interarrival_max_ns = 0
    node._awaiting_triggered_buffer = False

    buffer = SimpleNamespace(
        get_system_timestamp=lambda: 0,
        get_status=lambda: driver_node.Aravis.BufferStatus.SUCCESS)
    stream = _FakeStream([buffer])

    def latch_during_publish(*unused_args):
        with node._assoc_lock:
            node._association_fault_latched = True

    node._publish = latch_during_publish
    monkeypatch.setattr(driver_node, '_sample_clock_pair',
                        lambda: (10_000_000_000, 4_000_000_000))
    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)

    node._pump(stream)

    assert stream.pushed == [buffer]
    assert node._n_pop == 1


def test_acquisition_worker_does_not_reconnect_after_latched_fault(
        monkeypatch):
    node = object.__new__(Ct020DriverNode)
    node._stop = threading.Event()
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = False
    node._association_fault_reason = ''
    node._actual_packet_size = 1400
    node._cam_desc = 'fake camera'
    node.n_buffers = 0
    node.reconnect_period = 0.0
    node._context_ok = lambda: True
    node._set_trigger_ready = lambda unused_ready: None
    node._tune_stream = lambda unused_stream: 'test'
    node._quarantine_trigger_startup = lambda unused_stream: None
    node._begin_acquisition = lambda: None
    node._end_acquisition = lambda unused_reason: None
    node._fatal_reason_snapshot = lambda: ''
    logger = _FakeLogger()
    logger.info = lambda unused_message: None
    node.get_logger = lambda: logger

    stream = object()
    camera = SimpleNamespace(
        create_stream=lambda unused_callback, unused_data: stream,
        get_payload=lambda: 2_013_760,
        start_acquisition=lambda: None,
        stop_acquisition=lambda: None)
    opens = []

    def open_camera():
        opens.append(True)
        return camera

    def fail_pump(unused_stream, unused_cam=None):
        node._association_fault_latched = True
        node._association_fault_reason = 'test association fault'
        raise RuntimeError('test association fault')

    node._open_camera = open_camera
    node._pump = fail_pump
    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)

    node._acq_loop()

    assert len(opens) == 1
    assert any('will not reconnect' in item for item in logger.errors)


def test_bounded_publication_queue_never_overwrites_or_blocks():
    node = object.__new__(Ct020DriverNode)
    node.publish_queue_depth = 2
    node._publish_cv = threading.Condition()
    node._publish_queue = deque()
    node._publish_reserved = 0
    node._publish_inflight = False
    node._publish_accepting = True
    node._stats_lock = threading.Lock()
    node._n_enqueued = 0
    node._publish_queue_highwater = 0
    node._publish_queue_overflows = 0
    fatals = []
    node._record_publish_fatal = fatals.append

    first = SimpleNamespace(enqueued_monotonic_ns=1)
    second = SimpleNamespace(enqueued_monotonic_ns=2)
    assert node._reserve_publication_slot()
    assert node._commit_publication(first)
    assert node._reserve_publication_slot()
    assert node._commit_publication(second)

    assert node._reserve_publication_slot() is False
    assert list(node._publish_queue) == [first, second]
    assert node._publish_queue_overflows == 1
    assert node._publish_queue_highwater == 2
    assert len(fatals) == 1


def test_commit_accounts_item_before_worker_can_observe_it():
    node = object.__new__(Ct020DriverNode)
    node._publish_cv = threading.Condition()
    node._publish_reserved = 1
    node._publish_accepting = True
    node._publish_inflight = False
    node._stats_lock = threading.Lock()
    node._n_enqueued = 0
    node._publish_queue_highwater = 0
    observed_counts = []

    class _ObservingQueue(deque):
        def append(self, item):
            observed_counts.append(node._n_enqueued)
            super().append(item)

    node._publish_queue = _ObservingQueue()
    item = SimpleNamespace(enqueued_monotonic_ns=1)

    assert node._commit_publication(item)
    assert observed_counts == [1]
    assert node._n_enqueued == 1
    assert node._publish_queue_highwater == 1


def test_association_publish_failure_is_node_fatal():
    node = object.__new__(Ct020DriverNode)
    node._context_ok = lambda: True

    class _BrokenPublisher:
        def publish(self, unused_msg):
            raise RuntimeError('dds write failed')

    node.pub_assoc = _BrokenPublisher()
    fatals = []
    node._record_publish_fatal = fatals.append

    with pytest.raises(RuntimeError, match='dds write failed'):
        node._publish_association_or_fatal(object())
    assert fatals == [
        'FrameTriggerAssociation publish failed: dds write failed']


def _publisher_worker_node(item):
    node = object.__new__(Ct020DriverNode)
    node._publish_cv = threading.Condition()
    node._publish_queue = deque([item])
    node._publisher_stop = False
    node._publish_inflight = False
    node._publish_inflight_enqueue_ns = 0
    node._publisher_worker_exited = False
    node.publish_queue_max_age_s = 0.5
    node._context_ok = lambda: True
    node._stats_lock = threading.Lock()
    node._publish_failures = 0
    node._publish_discarded = 0
    node._n_unassociated_pub = 0
    fatals = []
    node._record_publish_fatal = fatals.append
    return node, fatals


def test_publisher_worker_rejects_item_already_over_age(monkeypatch):
    item = SimpleNamespace(enqueued_monotonic_ns=1)
    node, fatals = _publisher_worker_node(item)
    published = []
    node._publish_item = published.append
    monkeypatch.setattr(driver_node.time, 'monotonic_ns',
                        lambda: 600_000_002)

    node._publisher_loop()

    assert published == []
    assert node._publish_failures == 1
    assert node._publish_discarded == 1
    assert len(fatals) == 1
    assert 'before DDS publish' in fatals[0]


def test_publisher_worker_detects_age_crossed_inside_publish(monkeypatch):
    item = SimpleNamespace(enqueued_monotonic_ns=0)
    node, fatals = _publisher_worker_node(item)
    published = []
    node._publish_item = published.append
    samples = iter((400_000_000, 600_000_001))
    monkeypatch.setattr(driver_node.time, 'monotonic_ns',
                        lambda: next(samples))

    node._publisher_loop()

    assert published == [item]
    assert node._publish_failures == 1
    assert node._publish_discarded == 0
    assert len(fatals) == 1
    assert 'after DDS publish' in fatals[0]


def test_camera_info_failure_does_not_count_complete_pair():
    item = SimpleNamespace(
        image=object(), camera_info=object(),
        unassociated=False,
        enqueued_monotonic_ns=driver_node.time.monotonic_ns())
    node, fatals = _publisher_worker_node(item)
    node._n_pub = 0
    node._t_pub_sum = 0.0
    node._t_pub_max = 0.0
    node._n_pub_timed = 0
    node._publish_duration_window = deque(maxlen=4)
    image_calls = []
    node.pub_img = SimpleNamespace(
        publish=lambda msg: image_calls.append(msg))

    def fail_info(unused_msg):
        raise RuntimeError('camera info write failed')

    node.pub_info = SimpleNamespace(publish=fail_info)

    node._publisher_loop()

    assert image_calls == [item.image]
    assert node._n_pub == 0
    assert node._publish_failures == 1
    assert node._publish_discarded == 1
    assert len(fatals) == 1
    assert 'camera info write failed' in fatals[0]


def test_unassociated_pair_is_published_only_on_evidence_topics():
    node = object.__new__(Ct020DriverNode)
    node._stats_lock = threading.Lock()
    node._n_pub = 0
    node._n_unassociated_pub = 0
    node._t_pub_sum = 0.0
    node._t_pub_max = 0.0
    node._n_pub_timed = 0
    node._publish_duration_window = deque(maxlen=4)
    synchronized_images = []
    synchronized_infos = []
    evidence_images = []
    evidence_infos = []
    node.pub_img = SimpleNamespace(publish=synchronized_images.append)
    node.pub_info = SimpleNamespace(publish=synchronized_infos.append)
    node.pub_unassociated_img = SimpleNamespace(publish=evidence_images.append)
    node.pub_unassociated_info = SimpleNamespace(publish=evidence_infos.append)
    item = SimpleNamespace(
        image=object(), camera_info=object(), unassociated=True)

    node._publish_item(item)

    assert synchronized_images == []
    assert synchronized_infos == []
    assert evidence_images == [item.image]
    assert evidence_infos == [item.camera_info]
    assert node._n_pub == 1
    assert node._n_unassociated_pub == 1


def test_associated_pair_is_published_only_on_clean_topics():
    node = object.__new__(Ct020DriverNode)
    node._stats_lock = threading.Lock()
    node._n_pub = 0
    node._n_unassociated_pub = 0
    node._t_pub_sum = 0.0
    node._t_pub_max = 0.0
    node._n_pub_timed = 0
    node._publish_duration_window = deque(maxlen=4)
    synchronized_images = []
    synchronized_infos = []
    evidence_images = []
    evidence_infos = []
    node.pub_img = SimpleNamespace(publish=synchronized_images.append)
    node.pub_info = SimpleNamespace(publish=synchronized_infos.append)
    node.pub_unassociated_img = SimpleNamespace(publish=evidence_images.append)
    node.pub_unassociated_info = SimpleNamespace(publish=evidence_infos.append)
    item = SimpleNamespace(
        image=object(), camera_info=object(), unassociated=False)

    node._publish_item(item)

    assert synchronized_images == [item.image]
    assert synchronized_infos == [item.camera_info]
    assert evidence_images == []
    assert evidence_infos == []
    assert node._n_pub == 1
    assert node._n_unassociated_pub == 0


def test_watchdog_fails_closed_when_acquisition_worker_dies():
    node = object.__new__(Ct020DriverNode)
    node._publisher_thread = SimpleNamespace(is_alive=lambda: True)
    node._publisher_stop = False
    node._thread = SimpleNamespace(is_alive=lambda: False)
    node._stop = threading.Event()
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = False
    node._destroy_started = False
    node.publish_queue_max_age_s = 0.5
    node._publication_pipeline_snapshot = lambda: (0, 0, False, 0)
    fatals = []
    node._record_publish_fatal = fatals.append
    node._fatal_reason_snapshot = lambda: ''

    node._on_publish_pipeline_watchdog()

    assert fatals == ['camera acquisition worker is not alive']


def test_watchdog_keeps_ros_control_alive_after_latched_association_fault():
    node = object.__new__(Ct020DriverNode)
    node._publisher_thread = SimpleNamespace(is_alive=lambda: True)
    node._publisher_stop = False
    node._thread = SimpleNamespace(is_alive=lambda: False)
    node._stop = threading.Event()
    node._assoc_lock = threading.Lock()
    node._association_fault_latched = True
    node._destroy_started = False
    node.publish_queue_max_age_s = 0.5
    node._publication_pipeline_snapshot = lambda: (0, 0, False, 0)
    fatals = []
    node._record_publish_fatal = fatals.append
    node._fatal_reason_snapshot = lambda: ''

    node._on_publish_pipeline_watchdog()

    assert fatals == []
    assert node._stop.is_set() is False


def test_first_association_fault_evidence_is_preserved():
    node = object.__new__(Ct020DriverNode)
    node._assoc_lock = threading.Lock()
    node._association_fault_evidence = ''
    logger = _FakeLogger()
    node.get_logger = lambda: logger

    assert node._record_first_association_fault_evidence('first') is True
    assert node._record_first_association_fault_evidence('second') is False

    assert node._association_fault_evidence == 'first'
    assert logger.errors == ['first association fault evidence: first']
