#!/usr/bin/env python3
"""Health monitor for synchronized five-sensor raw collection.

The monitor deliberately does not rewrite or synchronize sensor messages. It
checks the already-established time contracts and writes a JSON status file.
Pre-trigger contract failures remain fail-closed. Once capture has started,
sensor, timing, association and hardware anomalies are recorded as runtime
annotations while rosbag and all still-healthy sensors continue recording.
"""

import argparse
from collections import deque
import copy
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from hikrobot_ct020_interfaces.msg import (
    FrameTriggerAssociation,
    TriggerEvent,
)
from autohar_data_capture_interfaces.msg import GnssNav, GnssRaw, GnssRmc
import rclpy
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool


ZERO_TRIGGER_KEYS = (
    'high_set_errors',
    'low_set_errors',
    'event_queue_overflows',
    'event_publish_errors',
    'unpublished_events',
    'realtime_clock_steps',
)

ZERO_CAMERA_KEYS = (
    'bad_buffers',
    'trigger_sequence_gaps',
    'unmatched_frames',
    'ambiguous_associations',
    'bad_buffer_associations',
    'camera_frame_id_gaps',
    'desync_transitions',
    'late_trigger_events',
    'source_rejects',
    'session_conflicts',
    'realtime_invalid_events',
    'release_failures',
    'stream_timeout_reconnects',
    'startup_quarantined_buffers',
    'publish_queue_overflows',
    'publish_failures',
    'publish_discarded',
    'post_association_enqueue_failures',
)

GAP_MAX_CONSECUTIVE = 2
GAP_MAX_PER_WINDOW = 2
GAP_WINDOW_NS = 60_000_000_000
GAP_RATIO_DENOMINATOR = 2000
RESYNC_REQUIRED_MATCHES = 3
LIDAR_FRESH_LOCK_FRAMES = 3
LIDAR_QOS_DEPTH = 10
GUARD_SCHEMA_VERSION = 6
GNSS_EPOCH_ALIGNMENT_LIMIT_NS = 2_000_000_000
NAV_FRAME_SIZE = 124
IMU_EXPECTED_PERIOD_NS = 2_000_000
MAX_RUNTIME_ANNOTATIONS = 256
MAX_EXCLUDED_EVIDENCE_SAMPLES = 256


def stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def rate_hz(samples):
    if len(samples) < 2:
        return 0.0
    elapsed_ns = samples[-1] - samples[0]
    if elapsed_ns <= 0:
        return 0.0
    return (len(samples) - 1) * 1e9 / elapsed_ns


def median_period_rate_hz(samples):
    """Return source cadence without treating missed observations as slowdown."""
    if len(samples) < 2:
        return 0.0
    ordered = list(samples)
    periods_ns = [current - previous
                  for previous, current in zip(ordered, ordered[1:])]
    if not periods_ns or any(period <= 0 for period in periods_ns):
        return 0.0
    period_ns = statistics.median(periods_ns)
    return 1e9 / period_ns


def maximum_gap_s(samples):
    ordered = list(samples)
    if len(ordered) < 2:
        return 0.0
    return max(current - previous
               for previous, current in zip(ordered, ordered[1:])) / 1e9


def receive_stream_timed_out(now_ns, last_receive_ns, start_ns, timeout_ns):
    """Allow one timeout interval for the first sample after start."""
    reference_ns = (last_receive_ns
                    if last_receive_ns is not None else start_ns)
    return reference_ns is None or now_ns - reference_ns > timeout_ns


def inferred_missing_frames(previous_stamp_ns, current_stamp_ns,
                            expected_rate_hz):
    """Infer only whole missing periods; normal jitter remains zero."""
    if previous_stamp_ns is None or expected_rate_hz <= 0.0:
        return 0
    delta_ns = int(current_stamp_ns) - int(previous_stamp_ns)
    if delta_ns <= 0:
        return 0
    periods = delta_ns * float(expected_rate_hz) / 1_000_000_000.0
    if periods < 1.5:
        return 0
    return max(0, int(periods + 0.5) - 1)


def expected_rcl_context_shutdown(stop_requested, context_ok):
    """Accept RCLError only after the supervisor requested ROS teardown."""
    return bool(stop_requested and not context_ok)


def diagnostic_values(status):
    return {item.key: item.value for item in status.values}


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.%d' % os.getpid())
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2,
                  sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class AsyncStatusWriter:
    """Coalesce periodic health snapshots outside the ROS executor thread."""

    def __init__(self, path):
        self.path = Path(path)
        self._condition = threading.Condition()
        self._pending = None
        self._submitted_version = 0
        self._written_version = 0
        self._error = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name='capture-guard-status-writer', daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None and self._closed:
                    return
                version, payload = self._pending
                self._pending = None
            try:
                atomic_write_json(self.path, payload)
            except Exception as exc:  # surfaced by submit/check_error
                with self._condition:
                    self._error = exc
                    self._condition.notify_all()
                return
            with self._condition:
                self._written_version = max(self._written_version, version)
                self._condition.notify_all()

    def submit(self, payload):
        with self._condition:
            if self._closed:
                raise RuntimeError('status writer is closed')
            if self._error is not None:
                raise RuntimeError('status writer failed: %s' % self._error)
            self._submitted_version += 1
            version = self._submitted_version
            # Only the newest periodic status matters. A waiter for an older
            # version is also satisfied when a newer coalesced version lands.
            self._pending = (version, payload)
            self._condition.notify_all()
            return version

    def wait(self, version, timeout_s=5.0):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._written_version < version:
                if self._error is not None:
                    raise RuntimeError(
                        'status writer failed: %s' % self._error)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError('status writer flush timed out')
                self._condition.wait(remaining)

    def check_error(self):
        with self._condition:
            return self._error

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise TimeoutError('status writer thread did not stop')
        error = self.check_error()
        if error is not None:
            raise RuntimeError('status writer failed: %s' % error)


class CaptureGuard(Node):
    def __init__(self, args):
        super().__init__('autohar_sync_capture_guard')
        self.args = args
        self.status_path = Path(args.status_file)
        self.fault_path = Path(args.fault_file)
        self.stop_file = Path(args.stop_file)
        self._status_writer = AsyncStatusWriter(self.status_path)
        self._last_status_version = 0
        self.started_monotonic_ns = time.monotonic_ns()
        self.capture_started_monotonic_ns = None
        self.terminal = False
        self.clean_shutdown = False
        self.capture_started = False
        self.ready = False
        self.faults = []
        self.runtime_annotations = []
        self.runtime_annotation_events = 0
        self.runtime_annotations_truncated = 0
        self.session_id = ''
        self.last_trigger_sequence = None
        self.last_trigger_schedule_slot = None
        self.last_trigger_missed_schedule_slots = 0
        self.last_trigger_stamp_ns = None
        self.last_trigger_edge_monotonic_ns = None
        self.last_association_sequence = None
        self.last_camera_frame_id = None
        self.association_continuity_tainted = False
        self.recoverable_camera_gaps = 0
        self.recoverable_camera_schedule_gaps = 0
        self.unassociated_camera_frames = 0
        self.camera_gap_consecutive = 0
        self.camera_gap_max_consecutive = 0
        self.resync_matched_frames = 0
        self.excluded_camera_sequences = []
        self.excluded_camera_schedule_slots = []
        self.unassociated_camera_frame_ids = []
        self.excluded_camera_sequences_truncated = 0
        self.excluded_camera_schedule_slots_truncated = 0
        self.unassociated_camera_frame_ids_truncated = 0
        self.expired_pending_events = 0
        self.expired_pending_associations = 0
        self.last_lidar_stamp_ns = None
        self.last_lidar_receive_ns = None
        self.last_lidar_signed_age_ms = None
        self.last_lidar_age_ns = None
        self.lidar_callback_interval_max_ms = 0.0
        self.lidar_delivery_backlog_active = False
        self.lidar_delivery_backlog_started_ns = None
        self.lidar_delivery_backlog_previous_age_ns = None
        self.lidar_delivery_backlog_events = 0
        self.lidar_delivery_backlog_event_times = deque()
        self.lidar_delivery_backlog_frames = 0
        self.lidar_delivery_backlog_current_frames = 0
        self.lidar_delivery_backlog_max_frames = 0
        self.lidar_delivery_backlog_peak_age_ms = 0.0
        self.lidar_time_fresh_locked = False
        self.lidar_fresh_streak = 0
        self.lidar_messages_seen = 0
        self.startup_lidar_quarantined_frames = 0
        self.startup_lidar_discontinuities = 0
        self.startup_lidar_max_abs_age_ms = 0.0
        self.last_trigger_receive_ns = None
        self.last_association_receive_ns = None
        self.last_trigger_diag_receive_ns = None
        self.last_camera_diag_receive_ns = None
        self.last_imu_diag_receive_ns = None
        self.last_gnss_diag_receive_ns = None
        self.acquisition_epoch = None
        self.association_acquisition_epoch = None
        self.events = 0
        self.associations = 0
        self.matched = 0
        self.paired_evidence = 0
        self.lidar_frames = 0
        self.recoverable_lidar_gaps = 0
        self.lidar_gap_max_consecutive = 0
        self.trigger_times = deque(maxlen=args.rate_window)
        self.lidar_receive_times = deque(maxlen=args.rate_window)
        self.lidar_stamps = deque(maxlen=args.rate_window)
        self.camera_stamps = deque(maxlen=args.rate_window)
        self.imu_stamps = deque(maxlen=max(args.rate_window, 100))
        self.gnss_nav_stamps = deque(maxlen=args.rate_window)
        self.gnss_rmc_stamps = deque(maxlen=args.rate_window)
        self.last_imu_stamp_ns = None
        self.last_imu_receive_ns = None
        self.last_gnss_nav_stamp_ns = None
        self.last_gnss_nav_receive_ns = None
        self.last_gnss_nav_monotonic_ns = None
        self.last_gnss_rmc_stamp_ns = None
        self.last_gnss_rmc_receive_ns = None
        self.last_gnss_rmc_monotonic_ns = None
        self.last_gnss_raw_receive_ns = None
        self.last_gnss_raw_sequence = None
        self.imu_messages = 0
        self.recoverable_imu_gaps = 0
        self.recoverable_imu_missing_samples = 0
        self.recoverable_imu_max_gap_s = 0.0
        self.gnss_nav_messages = 0
        self.gnss_rmc_messages = 0
        self.gnss_raw_chunks = 0
        self.gnss_solution_statuses = {}
        self.gnss_position_types = {}
        self.gnss_timing = {}
        self.imu_diag = {}
        self.gnss_diag = {}
        self.pending_events = {}
        self.pending_associations = {}
        self.trigger_diag = {}
        self.camera_diag = {}
        self.last_status_print_ns = 0

        reliable_events = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=128,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        ready_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        lidar_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        imu_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=256,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        gnss_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=256,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            TriggerEvent, '/camera/trigger_event', self._on_trigger,
            reliable_events)
        self.create_subscription(
            FrameTriggerAssociation,
            '/camera/frame_trigger_association', self._on_association,
            reliable_events)
        self.create_subscription(
            Bool, '/camera/hardware_trigger_ready', self._on_ready,
            ready_qos)
        self.create_subscription(
            PointCloud2, args.lidar_topic, self._on_lidar, lidar_qos)
        self.create_subscription(Imu, '/imu/data', self._on_imu, imu_qos)
        self.create_subscription(
            GnssNav, '/gnss/nav', self._on_gnss_nav, gnss_qos)
        self.create_subscription(
            GnssRmc, '/gnss/rmc', self._on_gnss_rmc, gnss_qos)
        self.create_subscription(
            GnssRaw, '/gnss/nav/raw', self._on_gnss_raw, gnss_qos)
        self.create_subscription(
            DiagnosticArray, '/diagnostics', self._on_diagnostics, 50)
        self.create_timer(1.0, self._on_timer)
        self._write_status()
        self._flush_status_writer()

    def _fault(self, reason):
        if self.capture_started:
            self.runtime_annotation_events = getattr(
                self, 'runtime_annotation_events', 0) + 1
            if reason in self.runtime_annotations:
                return
            if len(self.runtime_annotations) >= MAX_RUNTIME_ANNOTATIONS:
                self.runtime_annotations_truncated = getattr(
                    self, 'runtime_annotations_truncated', 0) + 1
                if self.runtime_annotations_truncated == 1:
                    self.get_logger().error(
                        'runtime annotation detail limit reached; counters '
                        'continue while capture remains active')
                return
            self.runtime_annotations.append(reason)
            self.get_logger().error(
                'runtime anomaly annotated; capture continues: %s' % reason)
            try:
                self._write_status()
            except Exception as exc:
                status_reason = 'guard status writer failed: %s' % exc
                if status_reason not in self.runtime_annotations:
                    self.runtime_annotations.append(status_reason)
            return
        if reason in self.faults:
            return
        first_fault = not self.faults
        self.faults.append(reason)
        self.get_logger().error('capture fault: %s' % reason)
        # The supervisor only needs one durable fault edge to stop the run.
        # Persisting and fsyncing every follow-on reason from ROS callbacks can
        # itself stall the executor and amplify DDS/recorder backlog.  Keep all
        # unique reasons in the in-memory/final health payload, but latch only
        # the first one synchronously for immediate fail-closed supervision.
        if first_fault:
            self.fault_path.parent.mkdir(parents=True, exist_ok=True)
            with self.fault_path.open('a', encoding='utf-8') as stream:
                stream.write('%s %s\n' % (
                    time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    reason))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                self._write_status()
            except Exception as exc:
                status_reason = 'guard status writer failed: %s' % exc
                if status_reason not in self.faults:
                    self.faults.append(status_reason)

    def _on_ready(self, msg):
        was_ready = self.ready
        self.ready = bool(msg.data)
        if (was_ready and self.capture_started and not self.ready
                and not self._stopping()):
            self._fault('camera trigger-ready dropped during capture')

    def _stopping(self):
        return self.stop_file.exists()

    def _pair_evidence(self, key):
        event = self.pending_events.get(key)
        association = self.pending_associations.get(key)
        if event is None or association is None:
            return
        if (association['require_header_match']
                and association['header_stamp_ns'] != event['stamp_ns']):
            self._fault('association header stamp differs from trigger for '
                        'session/sequence %s/%d' % key)
        if association['trigger_stamp_ns'] != event['stamp_ns']:
            self._fault('association trigger_stamp differs from trigger for '
                        'session/sequence %s/%d' % key)
        if association['trigger_monotonic_ns'] != event['monotonic_ns']:
            self._fault('association monotonic edge differs from trigger for '
                        'session/sequence %s/%d' % key)
        self.paired_evidence += 1
        del self.pending_events[key]
        del self.pending_associations[key]

    def _account_recoverable_camera_gaps(self, count, _event_ns):
        """Record association and schedule gaps without stopping capture."""
        if count <= 0:
            return
        self.camera_gap_consecutive += count
        self.camera_gap_max_consecutive = max(
            self.camera_gap_max_consecutive,
            self.camera_gap_consecutive)

    def _on_trigger(self, msg):
        now_ns = time.monotonic_ns()
        # A physical edge has already occurred. From this point onward every
        # anomaly is evidence to annotate, never a reason to stop rosbag.
        self.capture_started = True
        if self.capture_started_monotonic_ns is None:
            self.capture_started_monotonic_ns = now_ns
        if not self.lidar_time_fresh_locked:
            self._fault(
                'camera capture began without LiDAR time freshness lock')
        if not self._aux_sensors_ready(
                now_ns, allow_imu_frame_gap=self.capture_started):
            self._fault(
                ('HI14/GNSS streams became unavailable during capture'
                 if self.capture_started else
                 'camera capture began before HI14/GNSS streams were ready'))
        self.last_trigger_receive_ns = now_ns
        self.events += 1
        self.trigger_times.append(int(msg.edge_monotonic_ns) or now_ns)
        trigger_stamp_ns = stamp_to_ns(msg.header.stamp)
        scheduled_stamp_ns = stamp_to_ns(msg.scheduled_stamp)
        self.camera_stamps.append(trigger_stamp_ns)
        edge_monotonic_ns = int(msg.edge_monotonic_ns)
        scheduled_monotonic_ns = int(msg.scheduled_monotonic_ns)
        if trigger_stamp_ns <= 0:
            self._fault('camera trigger CLOCK_REALTIME stamp is zero/invalid')
        if edge_monotonic_ns <= 0:
            self._fault('camera trigger monotonic edge is zero/invalid')
        if scheduled_stamp_ns <= 0 or scheduled_monotonic_ns <= 0:
            self._fault('camera scheduled trigger time is zero/invalid')
        schedule_error_ns = int(msg.schedule_error_ns)
        if (edge_monotonic_ns - scheduled_monotonic_ns
                != schedule_error_ns):
            self._fault('trigger monotonic schedule_error is inconsistent')
        if trigger_stamp_ns - scheduled_stamp_ns != schedule_error_ns:
            self._fault('trigger CLOCK_REALTIME schedule projection is '
                        'inconsistent')
        if (int(msg.set_call_duration_ns)
                != int(msg.software_timestamp_uncertainty_ns)):
            self._fault('trigger timestamp uncertainty fields disagree')
        sensor_age_s = abs(time.time_ns() - trigger_stamp_ns) / 1e9
        if sensor_age_s > self.args.max_sensor_age_s:
            self._fault('camera trigger stamp differs from CLOCK_REALTIME by '
                        '%.3fs' % sensor_age_s)
        if (self.last_trigger_stamp_ns is not None
                and trigger_stamp_ns <= self.last_trigger_stamp_ns):
            self._fault('camera trigger CLOCK_REALTIME stamp is not '
                        'strictly increasing')
        if (self.last_trigger_edge_monotonic_ns is not None
                and edge_monotonic_ns
                <= self.last_trigger_edge_monotonic_ns):
            self._fault('camera trigger monotonic edge is not strictly '
                        'increasing')
        self.last_trigger_stamp_ns = trigger_stamp_ns
        self.last_trigger_edge_monotonic_ns = edge_monotonic_ns

        if not self.session_id:
            self.session_id = msg.session_id
        elif msg.session_id != self.session_id:
            self._fault('trigger session changed from %s to %s' % (
                self.session_id, msg.session_id))

        sequence = int(msg.sequence)
        schedule_slot = int(msg.schedule_slot)
        missed_schedule_slots = int(msg.missed_schedule_slots)
        if sequence <= 0 or schedule_slot <= 0 or missed_schedule_slots < 0:
            self._fault(
                'invalid trigger schedule identity sequence=%d slot=%d '
                'missed=%d' %
                (sequence, schedule_slot, missed_schedule_slots))
        schedule_identity_valid = (
            schedule_slot - sequence == missed_schedule_slots)
        if not schedule_identity_valid:
            self._fault(
                'trigger schedule identity is inconsistent: slot=%d '
                'sequence=%d missed=%d' %
                (schedule_slot, sequence, missed_schedule_slots))

        previous_sequence = self.last_trigger_sequence
        previous_schedule_slot = self.last_trigger_schedule_slot
        previous_missed = self.last_trigger_missed_schedule_slots
        if previous_sequence is not None:
            expected = self.last_trigger_sequence + 1
            if sequence != expected:
                self._fault('trigger sequence gap: expected %d got %d' % (
                    expected, sequence))
            missed_delta = missed_schedule_slots - previous_missed
            expected_slot_delta = 1 + missed_delta
            actual_slot_delta = schedule_slot - previous_schedule_slot
            if (missed_delta < 0
                    or actual_slot_delta != expected_slot_delta):
                self._fault(
                    'trigger schedule progression is inconsistent: '
                    'sequence=%d slot_delta=%d missed_delta=%d' %
                    (sequence, actual_slot_delta, missed_delta))
                schedule_identity_valid = False
        else:
            missed_delta = missed_schedule_slots

        if schedule_identity_valid and missed_delta > 0:
            first_skipped_slot = (sequence if previous_schedule_slot is None
                                  else previous_schedule_slot + 1)
            derived_skip_count = max(0, schedule_slot - first_skipped_slot)
            if derived_skip_count != missed_delta:
                self._fault(
                    'trigger skipped-slot evidence count is inconsistent: '
                    'derived=%d missed_delta=%d' %
                    (derived_skip_count, missed_delta))
            else:
                self.recoverable_camera_schedule_gaps += missed_delta
                remaining = max(
                    0, MAX_EXCLUDED_EVIDENCE_SAMPLES
                    - len(self.excluded_camera_schedule_slots))
                retained = min(remaining, missed_delta)
                self.excluded_camera_schedule_slots.extend(range(
                    first_skipped_slot, first_skipped_slot + retained))
                self.excluded_camera_schedule_slots_truncated += (
                    missed_delta - retained)
                self._account_recoverable_camera_gaps(
                    missed_delta, edge_monotonic_ns or now_ns)
        self.last_trigger_sequence = sequence
        self.last_trigger_schedule_slot = schedule_slot
        self.last_trigger_missed_schedule_slots = missed_schedule_slots

        if msg.gpio_chip != self.args.gpio_chip:
            self._fault('unexpected GPIO chip %s' % msg.gpio_chip)
        if int(msg.gpio_line) != self.args.gpio_line:
            self._fault('unexpected GPIO line %d' % msg.gpio_line)
        if int(msg.active_value) != 1 or int(msg.idle_value) != 0:
            self._fault('unexpected GPIO polarity active=%d idle=%d' % (
                msg.active_value, msg.idle_value))
        if not msg.release_succeeded or not msg.line_low_confirmed:
            self._fault('DO3 release/low confirmation failed')
        if msg.realtime_step_detected:
            self._fault('CLOCK_REALTIME step detected by trigger node')
        lateness_limit_ns = self.args.max_lateness_us * 1000
        if abs(int(msg.schedule_error_ns)) > lateness_limit_ns:
            self._fault('schedule error %dns exceeds %dns' % (
                msg.schedule_error_ns, lateness_limit_ns))
        if int(msg.software_timestamp_uncertainty_ns) > lateness_limit_ns:
            self._fault('software edge timestamp uncertainty %dns exceeds '
                        '%dns' % (msg.software_timestamp_uncertainty_ns,
                                  lateness_limit_ns))
        key = (msg.session_id, int(msg.sequence))
        self.pending_events[key] = {
            'stamp_ns': trigger_stamp_ns,
            'monotonic_ns': edge_monotonic_ns,
            'received_monotonic_ns': now_ns,
        }
        self._pair_evidence(key)

    def _on_association(self, msg):
        now_ns = time.monotonic_ns()
        self.last_association_receive_ns = now_ns
        self.associations += 1
        sequence = int(msg.trigger_sequence)
        camera_frame_id = int(msg.camera_frame_id)
        matched_identity = (
            msg.status == FrameTriggerAssociation.STATUS_MATCHED
            and msg.matched
            and msg.header_rewritten
            and msg.association_state in (
                FrameTriggerAssociation.STATE_LOCKED,
                FrameTriggerAssociation.STATE_RESYNC)
            and msg.source_valid
            and msg.trigger_time_valid
            and msg.trigger_release_succeeded
            and msg.frame_id_valid
            and msg.frame_id_contiguous
        )
        recoverable_gap = (
            msg.status == FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT
            and not msg.matched
            and not msg.header_rewritten
            and msg.association_state == FrameTriggerAssociation.STATE_RESYNC
            and msg.source_valid
            and msg.trigger_time_valid
            and msg.trigger_release_succeeded
            and not msg.frame_id_valid
            and not msg.frame_id_contiguous
            and sequence > 0
            and camera_frame_id == 0
        )
        unassociated_frame = (
            msg.status == FrameTriggerAssociation.STATUS_FRAME_WITHOUT_TRIGGER
            and not msg.matched
            and not msg.header_rewritten
            and msg.association_state == FrameTriggerAssociation.STATE_DESYNC
            and not msg.source_valid
            and not msg.trigger_time_valid
            and not msg.trigger_release_succeeded
            and msg.frame_id_valid
            and msg.frame_id_contiguous
            and sequence == 0
            and camera_frame_id > 0
            and not msg.trigger_session_id
            and stamp_to_ns(msg.trigger_stamp) == 0
            and int(msg.trigger_monotonic_ns) == 0
            and stamp_to_ns(msg.header.stamp) == stamp_to_ns(msg.receive_stamp)
            and int(msg.receive_monotonic_ns) > 0
            and int(msg.receive_monotonic_ns)
            <= int(msg.decision_monotonic_ns)
            and int(msg.receive_latency_ns) == 0
            and int(msg.aravis_buffer_status) == 0
        )
        if not matched_identity and not recoverable_gap and not unassociated_frame:
            self.association_continuity_tainted = True
            self._fault(
                'invalid frame association status=%d matched=%s rewrite=%s '
                'state=%d sequence=%d camera_frame_id=%d detail=%s' % (
                    msg.status, msg.matched, msg.header_rewritten,
                    msg.association_state, sequence, camera_frame_id,
                    msg.detail))
            # Unknown negative evidence remains fatal. Do not feed it into
            # continuity baselines and manufacture secondary physical gaps.
            return

        association_epoch = int(msg.acquisition_epoch)
        if self.association_acquisition_epoch is None:
            self.association_acquisition_epoch = association_epoch
        elif association_epoch != self.association_acquisition_epoch:
            self._fault('association acquisition_epoch changed from %d '
                        'to %d' % (self.association_acquisition_epoch,
                                   association_epoch))
        if (self.acquisition_epoch is not None
                and association_epoch != self.acquisition_epoch):
            self._fault('association acquisition_epoch does not match '
                        'camera diagnostics')

        if (not unassociated_frame and self.session_id
                and msg.trigger_session_id != self.session_id):
            self._fault('association session does not match trigger session')
        rebased_after_fatal = (
            self.association_continuity_tainted and matched_identity)
        if (not unassociated_frame and not rebased_after_fatal
                and self.last_association_sequence is not None):
            expected = self.last_association_sequence + 1
            if sequence != expected:
                self._fault(
                    'association trigger sequence gap: expected %d got %d'
                    % (expected, sequence))
        if not unassociated_frame:
            self.last_association_sequence = sequence
        if rebased_after_fatal:
            self.last_camera_frame_id = camera_frame_id
            self.association_continuity_tainted = False

        if recoverable_gap:
            self.recoverable_camera_gaps += 1
            self._account_recoverable_camera_gaps(1, now_ns)
            if (len(self.excluded_camera_sequences)
                    < MAX_EXCLUDED_EVIDENCE_SAMPLES):
                self.excluded_camera_sequences.append(sequence)
            else:
                self.excluded_camera_sequences_truncated += 1
        elif unassociated_frame:
            self.unassociated_camera_frames += 1
            self._account_recoverable_camera_gaps(1, now_ns)
            if (len(self.unassociated_camera_frame_ids)
                    < MAX_EXCLUDED_EVIDENCE_SAMPLES):
                self.unassociated_camera_frame_ids.append(camera_frame_id)
            else:
                self.unassociated_camera_frame_ids_truncated += 1
            if self.last_camera_frame_id is not None:
                expected_frame = self.last_camera_frame_id + 1
                if camera_frame_id != expected_frame:
                    self._fault(
                        'unassociated camera FrameID gap: expected %d got %d'
                        % (expected_frame, camera_frame_id))
            self.last_camera_frame_id = camera_frame_id
        else:
            self.camera_gap_consecutive = 0
            if msg.association_state == FrameTriggerAssociation.STATE_RESYNC:
                self.resync_matched_frames += 1
            if (not rebased_after_fatal
                    and self.last_camera_frame_id is not None):
                expected_frame = self.last_camera_frame_id + 1
                if camera_frame_id != expected_frame:
                    self._fault('camera FrameID gap: expected %d got %d' % (
                        expected_frame, camera_frame_id))
            self.last_camera_frame_id = camera_frame_id
            self.matched += 1
        if not unassociated_frame:
            key = (msg.trigger_session_id, sequence)
            self.pending_associations[key] = {
                'header_stamp_ns': stamp_to_ns(msg.header.stamp),
                'trigger_stamp_ns': stamp_to_ns(msg.trigger_stamp),
                'trigger_monotonic_ns': int(msg.trigger_monotonic_ns),
                'received_monotonic_ns': now_ns,
                'require_header_match': matched_identity,
            }
            self._pair_evidence(key)

    def _reset_startup_lidar_freshness(self, reason):
        """Discard the pre-trigger acceptance window and require a relock."""
        was_locked = self.lidar_time_fresh_locked
        had_progress = was_locked or self.lidar_fresh_streak > 0
        self.lidar_time_fresh_locked = False
        self.lidar_fresh_streak = 0
        self.last_lidar_stamp_ns = None
        self.lidar_frames = 0
        self.lidar_receive_times.clear()
        self.lidar_stamps.clear()
        self.recoverable_lidar_gaps = 0
        self.lidar_gap_max_consecutive = 0
        if had_progress:
            self.get_logger().warning(
                'LiDAR startup freshness window reset: %s' % reason)
        return was_locked

    def _begin_lidar_delivery_backlog(self, now_mono_ns, signed_age_ns):
        self.lidar_delivery_backlog_active = True
        self.lidar_delivery_backlog_started_ns = now_mono_ns
        self.lidar_delivery_backlog_previous_age_ns = signed_age_ns
        self.lidar_delivery_backlog_events += 1
        self.lidar_delivery_backlog_event_times.append(now_mono_ns)
        while (self.lidar_delivery_backlog_event_times
               and self.lidar_delivery_backlog_event_times[0]
               < now_mono_ns - GAP_WINDOW_NS):
            self.lidar_delivery_backlog_event_times.popleft()
        self.lidar_delivery_backlog_current_frames = 1
        self.lidar_delivery_backlog_frames += 1
        self.lidar_delivery_backlog_max_frames = max(
            self.lidar_delivery_backlog_max_frames,
            self.lidar_delivery_backlog_current_frames)
        self.lidar_delivery_backlog_peak_age_ms = max(
            self.lidar_delivery_backlog_peak_age_ms,
            signed_age_ns / 1e6)
        total_limit = max(
            2,
            (self.lidar_frames + GAP_RATIO_DENOMINATOR - 1)
            // GAP_RATIO_DENOMINATOR)
        if len(self.lidar_delivery_backlog_event_times) > GAP_MAX_PER_WINDOW:
            self._fault(
                'LiDAR delivery backlog events in 60s=%d exceed %d' %
                (len(self.lidar_delivery_backlog_event_times),
                 GAP_MAX_PER_WINDOW))
        if self.lidar_delivery_backlog_events > total_limit:
            self._fault(
                'LiDAR delivery backlog events=%d exceed cumulative limit=%d'
                % (self.lidar_delivery_backlog_events, total_limit))
        self.get_logger().warning(
            'probable LiDAR callback delivery backlog: signed_age=%.3fs; '
            'requiring bounded monotonic catch-up' % (signed_age_ns / 1e9))

    def _finish_lidar_delivery_backlog(self, signed_age_ns):
        self.get_logger().warning(
            'LiDAR callback delivery backlog recovered after %d frames; '
            'signed_age=%.3fs' %
            (self.lidar_delivery_backlog_current_frames,
             signed_age_ns / 1e9))
        self.lidar_delivery_backlog_active = False
        self.lidar_delivery_backlog_started_ns = None
        self.lidar_delivery_backlog_previous_age_ns = None
        self.lidar_delivery_backlog_current_frames = 0

    def _check_runtime_lidar_age(self, now_mono_ns, signed_age_ns,
                                 callback_gap_ns, stamp_gap_ns,
                                 previous_age_ns):
        """Distinguish a bounded executor catch-up from a sensor clock fault."""
        limit_ns = int(self.args.max_sensor_age_s * 1_000_000_000)
        expected_period_ns = int(
            1_000_000_000 / self.args.expected_camera_rate_hz)
        jitter_margin_ns = max(5_000_000, expected_period_ns // 4)

        if signed_age_ns < -limit_ns:
            self._fault(
                'LiDAR header stamp is %.3fs in the future relative to '
                'CLOCK_REALTIME' % (-signed_age_ns / 1e9))
            return

        if signed_age_ns <= limit_ns:
            if self.lidar_delivery_backlog_active:
                self.lidar_delivery_backlog_current_frames += 1
                self.lidar_delivery_backlog_frames += 1
                self.lidar_delivery_backlog_max_frames = max(
                    self.lidar_delivery_backlog_max_frames,
                    self.lidar_delivery_backlog_current_frames)
                self._finish_lidar_delivery_backlog(signed_age_ns)
            return

        if self.lidar_delivery_backlog_active:
            self.lidar_delivery_backlog_current_frames += 1
            self.lidar_delivery_backlog_frames += 1
            self.lidar_delivery_backlog_max_frames = max(
                self.lidar_delivery_backlog_max_frames,
                self.lidar_delivery_backlog_current_frames)
            self.lidar_delivery_backlog_peak_age_ms = max(
                self.lidar_delivery_backlog_peak_age_ms,
                signed_age_ns / 1e6)
            recovery_age_ns = (
                now_mono_ns - self.lidar_delivery_backlog_started_ns)
            catching_up = (
                callback_gap_ns is not None
                and stamp_gap_ns is not None
                and self.lidar_delivery_backlog_previous_age_ns is not None
                and callback_gap_ns + jitter_margin_ns < stamp_gap_ns
                and signed_age_ns + jitter_margin_ns
                < self.lidar_delivery_backlog_previous_age_ns)
            if not catching_up:
                self._fault(
                    'LiDAR header remains stale without callback-backlog '
                    'catch-up: signed_age=%.3fs' % (signed_age_ns / 1e9))
            if self.lidar_delivery_backlog_current_frames > LIDAR_QOS_DEPTH:
                self._fault(
                    'LiDAR callback-backlog recovery frames=%d exceed QoS '
                    'depth=%d' %
                    (self.lidar_delivery_backlog_current_frames,
                     LIDAR_QOS_DEPTH))
            if recovery_age_ns > int(
                    self.args.lidar_timeout_s * 1_000_000_000):
                self._fault(
                    'LiDAR callback-backlog recovery exceeded %.3fs' %
                    self.args.lidar_timeout_s)
            self.lidar_delivery_backlog_previous_age_ns = signed_age_ns
            return

        backlog_evidence = (
            callback_gap_ns is not None
            and stamp_gap_ns is not None
            and previous_age_ns is not None
            and callback_gap_ns > stamp_gap_ns + jitter_margin_ns
            and signed_age_ns > previous_age_ns + jitter_margin_ns)
        if not backlog_evidence:
            self._fault(
                'LiDAR header is stale without callback-backlog evidence: '
                'signed_age=%.3fs limit=%.3fs' %
                (signed_age_ns / 1e9, self.args.max_sensor_age_s))
            return
        self._begin_lidar_delivery_backlog(now_mono_ns, signed_age_ns)

    def _on_lidar(self, msg):
        now_mono_ns = time.monotonic_ns()
        now_realtime_ns = time.time_ns()
        stamp_ns = stamp_to_ns(msg.header.stamp)
        previous_receive_ns = self.last_lidar_receive_ns
        previous_stamp_ns = self.last_lidar_stamp_ns
        previous_age_ns = self.last_lidar_age_ns
        self.lidar_messages_seen += 1
        self.last_lidar_receive_ns = now_mono_ns
        callback_gap_ns = (None if previous_receive_ns is None else
                           now_mono_ns - previous_receive_ns)
        if callback_gap_ns is not None:
            self.lidar_callback_interval_max_ms = max(
                self.lidar_callback_interval_max_ms,
                callback_gap_ns / 1e6)

        if stamp_ns <= 0:
            self._fault('LiDAR header stamp is zero/invalid')
            return
        signed_age_ns = now_realtime_ns - stamp_ns
        sensor_age_s = abs(signed_age_ns) / 1e9
        self.last_lidar_signed_age_ms = signed_age_ns / 1e6
        self.last_lidar_age_ns = signed_age_ns
        if (not self.capture_started
                and sensor_age_s > self.args.max_sensor_age_s):
            self.startup_lidar_quarantined_frames += 1
            self.startup_lidar_max_abs_age_ms = max(
                self.startup_lidar_max_abs_age_ms,
                sensor_age_s * 1000.0)
            was_locked = self._reset_startup_lidar_freshness(
                'stamp age %.3fs exceeds %.3fs' % (
                    sensor_age_s, self.args.max_sensor_age_s))
            if self.startup_lidar_quarantined_frames == 1:
                self.get_logger().warning(
                    'quarantining stale pre-trigger LiDAR frame: '
                    'signed_age=%.3fs limit=%.3fs' % (
                        signed_age_ns / 1e9,
                        self.args.max_sensor_age_s))
            if was_locked:
                self._write_status()
            return
        if self.capture_started:
            if not self.lidar_time_fresh_locked:
                self._fault(
                    'camera capture began without LiDAR time freshness lock')

        if previous_stamp_ns is not None and stamp_ns <= previous_stamp_ns:
            if self.capture_started:
                self._fault('LiDAR header stamp is not strictly increasing')
                return
            else:
                self.startup_lidar_discontinuities += 1
                was_locked = self._reset_startup_lidar_freshness(
                    'header stamp is not strictly increasing')
                if was_locked:
                    self._write_status()
        missing = inferred_missing_frames(
            previous_stamp_ns, stamp_ns,
            self.args.expected_camera_rate_hz)
        if missing and not self.capture_started:
            self.startup_lidar_discontinuities += 1
            was_locked = self._reset_startup_lidar_freshness(
                'inferred pre-trigger LiDAR gap=%d' % missing)
            if was_locked:
                self._write_status()
            missing = 0
        elif missing:
            self.recoverable_lidar_gaps += missing
            self.lidar_gap_max_consecutive = max(
                self.lidar_gap_max_consecutive, missing)
        if self.capture_started:
            stamp_gap_ns = (None if previous_stamp_ns is None else
                            stamp_ns - previous_stamp_ns)
            self._check_runtime_lidar_age(
                now_mono_ns, signed_age_ns, callback_gap_ns, stamp_gap_ns,
                previous_age_ns)
        self.lidar_frames += 1
        self.lidar_receive_times.append(now_mono_ns)
        self.lidar_stamps.append(stamp_ns)
        self.last_lidar_stamp_ns = stamp_ns
        if not self.capture_started:
            self.lidar_fresh_streak += 1
            if (not self.lidar_time_fresh_locked
                    and self.lidar_fresh_streak
                    >= LIDAR_FRESH_LOCK_FRAMES):
                self.lidar_time_fresh_locked = True
                self.get_logger().info(
                    'LiDAR time freshness locked after %d consecutive '
                    'pre-trigger frames' % self.lidar_fresh_streak)
                self._write_status()

    def _check_source_age(self, label, stamp_ns):
        age_s = abs(time.time_ns() - stamp_ns) / 1e9
        if age_s > self.args.max_sensor_age_s:
            self._fault('%s source stamp differs from CLOCK_REALTIME by '
                        '%.3fs' % (label, age_s))

    def _check_gnss_time(self, label, stamp_ns, receive_realtime_ns,
                         receive_monotonic_ns, now_ns):
        # Receiver timestamps describe acquisition; callback time also includes
        # DDS/executor backlog. Keep both checks, without calling backlog a
        # source-clock fault or allowing it to satisfy the startup ready gate.
        limit_s = self.args.max_sensor_age_s
        delivery_s = (now_ns - receive_monotonic_ns) / 1e9
        source_age_s = (receive_realtime_ns - stamp_ns) / 1e9
        previous = self.gnss_timing.get(label, {})
        backlog = delivery_s > limit_s
        self.gnss_timing[label] = {
            'source_age_s': source_age_s,
            'delivery_age_s': delivery_s,
            'delivery_backlog': backlog,
            'delayed_messages': previous.get('delayed_messages', 0) + int(backlog),
            'max_delivery_age_s': max(
                previous.get('max_delivery_age_s', 0.0), delivery_s),
        }
        if receive_realtime_ns <= 0 or receive_monotonic_ns <= 0:
            self._fault('%s receive-clock evidence is invalid' % label)
            return
        if delivery_s < 0:
            self._fault('%s receive monotonic time is in the future' % label)
        current_realtime_ns = time.time_ns()
        current_monotonic_ns = time.monotonic_ns()
        clock_step_s = (
            (current_realtime_ns - receive_realtime_ns)
            - (current_monotonic_ns - receive_monotonic_ns)) / 1e9
        if abs(clock_step_s) > limit_s:
            self._fault('%s receive-clock evidence differs from current '
                        'dual clocks by %.3fs' % (label, clock_step_s))
        if abs(source_age_s) > limit_s:
            self._fault('%s source stamp differs from receiver CLOCK_REALTIME '
                        'by %.3fs' % (label, source_age_s))
        if backlog:
            if self.capture_started:
                self._fault('%s delivery backlog %.3fs exceeds %.3fs' %
                            (label, delivery_s, limit_s))
            elif not previous.get('delivery_backlog', False):
                self.get_logger().warning(
                    '%s startup delivery backlog %.3fs; waiting for fresh '
                    'receiver evidence before enabling capture' %
                    (label, delivery_s))

    def _check_gnss_epoch_alignment(self):
        if (self.last_gnss_nav_stamp_ns is None
                or self.last_gnss_rmc_stamp_ns is None
                or self.last_gnss_nav_monotonic_ns is None
                or self.last_gnss_rmc_monotonic_ns is None):
            return
        receive_delta_ns = (
            self.last_gnss_nav_monotonic_ns - self.last_gnss_rmc_monotonic_ns)
        if abs(receive_delta_ns) > 3_000_000_000:
            return
        source_delta_ns = (
            self.last_gnss_nav_stamp_ns - self.last_gnss_rmc_stamp_ns)
        # NAV is 5 Hz, RMC is 1 Hz; independent queues need not be handled
        # in source-time order. Compare epochs at the same receive instant.
        residual_ns = source_delta_ns - receive_delta_ns
        if abs(residual_ns) > GNSS_EPOCH_ALIGNMENT_LIMIT_NS:
            self._fault(
                'GNSS NAV/RMC epoch residual %.3fs after receiver-time '
                'alignment (source delta %.3fs, receive delta %.3fs)' %
                (residual_ns / 1e9, source_delta_ns / 1e9,
                 receive_delta_ns / 1e9))

    def _on_imu(self, msg):
        now_ns = time.monotonic_ns()
        stamp_ns = stamp_to_ns(msg.header.stamp)
        self.imu_messages += 1
        self.last_imu_receive_ns = now_ns
        if stamp_ns <= 0:
            self._fault('HI14 header stamp is zero/invalid')
            return
        if (self.last_imu_stamp_ns is not None
                and stamp_ns <= self.last_imu_stamp_ns):
            self._fault('HI14 source stamps are not strictly increasing')
        if self.last_imu_stamp_ns is not None:
            gap_s = (stamp_ns - self.last_imu_stamp_ns) / 1e9
            if gap_s > self.args.imu_max_gap_s:
                missing = max(
                    1,
                    int(round(
                        (stamp_ns - self.last_imu_stamp_ns) /
                        IMU_EXPECTED_PERIOD_NS)) - 1)
                self.recoverable_imu_gaps += 1
                self.recoverable_imu_missing_samples += missing
                self.recoverable_imu_max_gap_s = max(
                    self.recoverable_imu_max_gap_s, gap_s)
                self.get_logger().warning(
                    'HI14 forward source gap %.6fs: estimated %d missing '
                    'sample(s); marked recoverable and capture continues' %
                    (gap_s, missing))
        values = (
            msg.orientation.x, msg.orientation.y, msg.orientation.z,
            msg.orientation.w, msg.angular_velocity.x,
            msg.angular_velocity.y, msg.angular_velocity.z,
            msg.linear_acceleration.x, msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        )
        if not all(math.isfinite(float(value)) for value in values):
            self._fault('HI14 message contains a non-finite sample')
        self._check_source_age('HI14', stamp_ns)
        self.last_imu_stamp_ns = stamp_ns
        self.imu_stamps.append(stamp_ns)

    def _on_gnss_raw(self, msg):
        now_ns = time.monotonic_ns()
        sequence = int(msg.sequence)
        self.gnss_raw_chunks += 1
        self.last_gnss_raw_receive_ns = int(msg.receive_monotonic_ns)
        if sequence <= 0 or (self.last_gnss_raw_sequence is not None
                             and sequence != self.last_gnss_raw_sequence + 1):
            self._fault('GNSS NAV raw chunk sequence is not contiguous')
        if (msg.source_device != '/dev/gnss_nav'
                or int(msg.baud) != 460800 or not msg.data):
            self._fault('GNSS NAV raw evidence source/baud/data is invalid')
        if not 0 < int(msg.receive_monotonic_ns) <= now_ns:
            self._fault('GNSS NAV raw receive monotonic time is invalid')
        self.last_gnss_raw_sequence = sequence

    def _on_gnss_nav(self, msg):
        now_ns = time.monotonic_ns()
        stamp_ns = stamp_to_ns(msg.header.stamp)
        receive_realtime_ns = stamp_to_ns(msg.receive_realtime)
        receive_monotonic_ns = int(msg.receive_monotonic_ns)
        self.gnss_nav_messages += 1
        self.last_gnss_nav_receive_ns = receive_monotonic_ns
        if not msg.source_time_valid or stamp_ns <= 0:
            self._fault('GNSS NAV source time is invalid')
        if (self.last_gnss_nav_stamp_ns is not None
                and stamp_ns <= self.last_gnss_nav_stamp_ns):
            self._fault('GNSS NAV source stamps are not strictly increasing')
        if (self.last_gnss_nav_monotonic_ns is not None
                and receive_monotonic_ns < self.last_gnss_nav_monotonic_ns):
            self._fault('GNSS NAV receive monotonic time moved backwards')
        packet = bytes(msg.raw_packet)
        if (len(packet) != NAV_FRAME_SIZE
                or packet[:6] != b'\xaa\x44\xbd\x6c\x75\x00'):
            self._fault('GNSS NAV raw packet identity/length is invalid')
        if (msg.source_device != '/dev/gnss_nav'
                or int(msg.baud) != 460800
                or int(msg.message_id) != 0x0075):
            self._fault('GNSS NAV source/baud/message ID is invalid')
        expected_sow = int(msg.gps_week_time_raw) * 0.001
        if abs(float(msg.gps_sow_s) - expected_sow) > 1e-6:
            self._fault('GNSS NAV GPS week-time scale is not milliseconds')
        if (msg.antenna_setup != 'dual_antenna'
                or int(msg.position_type) == 0
                or int(msg.satellites_used) <= 0):
            self._fault('GNSS NAV solution/dual-antenna state is invalid')
        numeric = (
            msg.longitude_deg, msg.latitude_deg, msg.ellipsoid_height_m,
            msg.velocity_east_mps, msg.velocity_north_mps,
            msg.velocity_up_mps, msg.pdop, msg.hdop,
            msg.ground_speed_mps, msg.heading_deg,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            self._fault('GNSS NAV message contains a non-finite field')
        if not (0.0 <= float(msg.heading_deg) < 360.0):
            self._fault('GNSS NAV heading is outside [0,360)')
        if receive_realtime_ns <= 0 or receive_monotonic_ns <= 0:
            self._fault('GNSS NAV receive-clock evidence is invalid')
        self._check_gnss_time(
            'GNSS NAV', stamp_ns, receive_realtime_ns,
            receive_monotonic_ns, now_ns)
        position = str(int(msg.position_type))
        self.gnss_position_types[position] = (
            self.gnss_position_types.get(position, 0) + 1)
        self.last_gnss_nav_stamp_ns = stamp_ns
        self.last_gnss_nav_monotonic_ns = receive_monotonic_ns
        self.gnss_nav_stamps.append(stamp_ns)
        self._check_gnss_epoch_alignment()

    def _on_gnss_rmc(self, msg):
        now_ns = time.monotonic_ns()
        stamp_ns = stamp_to_ns(msg.header.stamp)
        receive_realtime_ns = stamp_to_ns(msg.receive_realtime)
        receive_monotonic_ns = int(msg.receive_monotonic_ns)
        self.gnss_rmc_messages += 1
        self.last_gnss_rmc_receive_ns = receive_monotonic_ns
        if not msg.source_time_valid or stamp_ns <= 0:
            self._fault('GNSS RMC source time is invalid')
        if (self.last_gnss_rmc_stamp_ns is not None
                and stamp_ns <= self.last_gnss_rmc_stamp_ns):
            self._fault('GNSS RMC source stamps are not strictly increasing')
        if (self.last_gnss_rmc_monotonic_ns is not None
                and receive_monotonic_ns < self.last_gnss_rmc_monotonic_ns):
            self._fault('GNSS RMC receive monotonic time moved backwards')
        if (msg.source_device != '/dev/gnss_com2'
                or int(msg.baud) != 115200
                or not msg.raw_sentence.startswith(('$GNRMC,', '$GPRMC,'))):
            self._fault('GNSS RMC raw source/baud/sentence is invalid')
        if not msg.solution_status or msg.solution_status == 'V':
            self._fault('GNSS RMC solution status is invalid: %s' %
                        msg.solution_status)
        if not all(math.isfinite(float(value)) for value in (
                msg.latitude_deg, msg.longitude_deg, msg.speed_mps,
                msg.track_deg)):
            self._fault('GNSS RMC message contains a non-finite field')
        if receive_realtime_ns <= 0 or receive_monotonic_ns <= 0:
            self._fault('GNSS RMC receive-clock evidence is invalid')
        self._check_gnss_time(
            'GNSS RMC', stamp_ns, receive_realtime_ns,
            receive_monotonic_ns, now_ns)
        status = msg.solution_status or '<empty>'
        self.gnss_solution_statuses[status] = (
            self.gnss_solution_statuses.get(status, 0) + 1)
        self.last_gnss_rmc_stamp_ns = stamp_ns
        self.last_gnss_rmc_monotonic_ns = receive_monotonic_ns
        self.gnss_rmc_stamps.append(stamp_ns)
        self._check_gnss_epoch_alignment()

    def _check_zero_values(self, name, values, keys):
        for key in keys:
            if key not in values:
                self._fault('%s diagnostic is missing key %s' %
                            (name, key))
                continue
            try:
                value = int(values[key])
            except ValueError:
                self._fault('%s diagnostic %s is not an integer: %s' % (
                    name, key, values[key]))
                continue
            if value != 0:
                self._fault('%s diagnostic %s=%d' % (name, key, value))

    def _check_imu_time_recovery(self, values):
        try:
            dropped = int(values['time_fault_dropped'])
        except (KeyError, TypeError, ValueError):
            self._fault('HI14 diagnostic time_fault_dropped is missing or '
                        'not an integer')
            return
        if dropped == 0:
            return
        # This is a lifetime counter, not the current fault state. Only admit
        # forward gaps whose discarded samples and completed re-anchors agree.
        # Resets, clock faults, missing evidence and pending recovery stay fatal.
        keys = ('device_time_gap_dropped', 'time_fault_reanchors',
                'time_fault_reanchors_armed', 'device_time_reset_events',
                'device_time_duplicate_events', 'host_clock_sample_faults')
        try:
            counters = {key: int(values[key]) for key in keys}
        except (KeyError, TypeError, ValueError) as exc:
            self._fault('HI14 timestamp recovery evidence is invalid: %s' % exc)
            return
        recovered = (
            dropped > 0
            and counters['device_time_gap_dropped'] == dropped
            and counters['time_fault_reanchors']
                == counters['time_fault_reanchors_armed'] > 0
            and counters['device_time_reset_events'] == 0
            and counters['device_time_duplicate_events'] == 0
            and counters['host_clock_sample_faults'] == 0
            and values.get('time_fault_policy')
                == 'drop_batch_reanchor_continue'
            and values.get('time_fault') == ''
            and values.get('serial_worker_alive') == 'true'
            and values.get('serial_worker_fault') == '')
        if not recovered:
            self._fault('HI14 timestamp recovery is not confirmed: '
                        'time_fault_dropped=%d' % dropped)
            return
        if dropped > getattr(self, '_reported_imu_time_fault_dropped', 0):
            self.get_logger().warning(
                'HI14 recovered forward timestamp gap: %d discarded '
                'sample(s), %d completed re-anchor(s); recorded as a gap' %
                (dropped, counters['time_fault_reanchors']))
            self._reported_imu_time_fault_dropped = dropped

    def _on_diagnostics(self, msg):
        for item in msg.status:
            if item.name not in ('ct020_gpio_trigger',
                                  'ct020_camera_driver',
                                  'hi14_imu_driver',
                                  'autohar_gnss_receiver'):
                continue
            values = diagnostic_values(item)
            if item.name == 'hi14_imu_driver':
                self.last_imu_diag_receive_ns = time.monotonic_ns()
                self.imu_diag = values
                self._check_zero_values(item.name, values, (
                    'decode_errors', 'dropped_total'))
                self._check_imu_time_recovery(values)
                if 'crc_errors' not in values:
                    self._fault('%s diagnostic is missing key crc_errors' %
                                item.name)
                else:
                    try:
                        crc_errors = int(values['crc_errors'])
                    except ValueError:
                        self._fault('%s diagnostic crc_errors is not an '
                                    'integer: %s' %
                                    (item.name, values['crc_errors']))
                    else:
                        if crc_errors < 0:
                            self._fault('%s diagnostic crc_errors=%d' %
                                        (item.name, crc_errors))
                expected = {
                    'stamp_source': 'system_time',
                    'relative_time_calibrated': 'true',
                    'serial_worker_alive': 'true',
                    'serial_worker_fault': '',
                    'time_fault': '',
                    'serial_stale_basis': 'raw_serial_bytes',
                    'crc_discard_policy': 'drop_bad_frame_continue',
                    'device_time_gap_policy': (
                        'record_forward_gap_continue'),
                }
                for key, wanted in expected.items():
                    if values.get(key, '').lower() != wanted.lower():
                        self._fault('HI14 diagnostic %s=%s expected %s' % (
                            key, values.get(key), wanted))
                if item.level >= DiagnosticStatus.ERROR:
                    self._fault('%s reported ERROR: %s' %
                                (item.name, item.message))
                continue
            if item.name == 'autohar_gnss_receiver':
                self.last_gnss_diag_receive_ns = time.monotonic_ns()
                self.gnss_diag = values
                self._check_zero_values(item.name, values, (
                    'nav_decode_errors', 'rmc_parse_errors'))
                expected = {
                    'nav_connected': 'true',
                    'gpsd_connected': 'true',
                    'nav_worker_alive': 'true',
                    'rmc_worker_alive': 'true',
                    'nav_crc_policy': (
                        'not_evaluated_by_operator_requirement'),
                    'antenna_setup': 'dual_antenna',
                }
                for key, wanted in expected.items():
                    if values.get(key, '').lower() != wanted.lower():
                        self._fault('GNSS diagnostic %s=%s expected %s' % (
                            key, values.get(key), wanted))
                if item.level >= DiagnosticStatus.ERROR:
                    self._fault('%s reported ERROR: %s' %
                                (item.name, item.message))
                continue
            if item.name == 'ct020_gpio_trigger':
                self.last_trigger_diag_receive_ns = time.monotonic_ns()
                self.trigger_diag = values
                self._check_zero_values(
                    item.name, values, ZERO_TRIGGER_KEYS)
                try:
                    diagnostic_missed = int(
                        values.get('missed_schedule_slots', ''))
                except (TypeError, ValueError):
                    self._fault(
                        'GPIO diagnostic missed_schedule_slots is not an '
                        'integer: %s' %
                        values.get('missed_schedule_slots'))
                else:
                    if diagnostic_missed < 0:
                        self._fault(
                            'GPIO diagnostic missed_schedule_slots=%d is '
                            'negative' % diagnostic_missed)
                    elif (diagnostic_missed
                          < self.recoverable_camera_schedule_gaps):
                        self._fault(
                            'GPIO diagnostic missed_schedule_slots=%d is '
                            'below authenticated TriggerEvent count=%d' %
                            (diagnostic_missed,
                             self.recoverable_camera_schedule_gaps))
                if values.get('fatal_error', ''):
                    self._fault('GPIO fatal_error=%s' %
                                values['fatal_error'])
                if (self.capture_started and not self._stopping()
                        and not self.faults):
                    expected_bools = {
                        'enabled': 'true',
                        'camera_ready': 'true',
                        'effective_camera_ready': 'true',
                        'gpio_claimed': 'true',
                        'worker_exited': 'false',
                        'trigger_inhibit_latched': 'false',
                    }
                    for key, expected in expected_bools.items():
                        actual = values.get(key, '').lower()
                        if actual != expected:
                            self._fault(
                                'GPIO diagnostic %s=%s expected %s' %
                                (key, actual, expected))
                    requested_text = values.get(
                        'cpu_affinity_requested', '')
                    applied_text = values.get(
                        'cpu_affinity_applied', '')
                    try:
                        requested_affinity = int(requested_text)
                        applied_affinity = int(applied_text)
                    except (TypeError, ValueError):
                        self._fault(
                            'GPIO CPU affinity is not an integer: '
                            'requested=%s applied=%s' %
                            (requested_text, applied_text))
                    else:
                        expected_affinity = self.args.expected_cpu_affinity
                        if (requested_affinity != expected_affinity
                                or applied_affinity != expected_affinity):
                            self._fault(
                                'GPIO CPU affinity mismatch expected=%d '
                                'requested=%d applied=%d' %
                                (expected_affinity, requested_affinity,
                                 applied_affinity))
                    try:
                        arm_count = int(values.get('arm_count', ''))
                    except (TypeError, ValueError):
                        self._fault('GPIO arm_count is not an integer: %s' %
                                    values.get('arm_count'))
                        arm_count = None
                    if arm_count is not None and arm_count != 1:
                        self._fault('GPIO arm_count changed to %s' %
                                    values.get('arm_count'))
            else:
                self.last_camera_diag_receive_ns = time.monotonic_ns()
                self.camera_diag = values
                self._check_zero_values(
                    item.name, values, ZERO_CAMERA_KEYS)
                expected_camera_contract = {
                    'publish_queue_capacity': str(
                        self.args.expected_publish_queue_depth),
                    'publisher_worker_alive': 'true',
                    'rmw_implementation_env': self.args.expected_camera_rmw,
                    'fastdds_publication_mode': (
                        self.args.expected_camera_publication_mode),
                    'fastdds_use_qos_from_xml': (
                        self.args.expected_fastdds_use_qos_from_xml),
                    'aravis_socket_buffer_mode': 'fixed',
                    'aravis_socket_buffer_requested_bytes': str(
                        self.args.expected_aravis_socket_buffer_bytes),
                    'aravis_socket_buffer_configured_bytes': str(
                        self.args.expected_aravis_socket_buffer_bytes),
                    'gv_packet_size_requested_bytes': str(
                        self.args.expected_camera_packet_size),
                    'gv_packet_size_minimum_bytes': str(
                        self.args.expected_minimum_camera_packet_size),
                    'recoverable_gap_max_consecutive_limit': str(
                        GAP_MAX_CONSECUTIVE),
                    'recoverable_gap_max_per_window': str(
                        GAP_MAX_PER_WINDOW),
                    'recoverable_gap_window_s': '60.0',
                    'recoverable_gap_ratio_denominator': str(
                        GAP_RATIO_DENOMINATOR),
                    'resync_required_matches': str(
                        RESYNC_REQUIRED_MATCHES),
                    'association_fault_latched': 'false',
                    'publish_pipeline_fatal': '',
                }
                for key, expected in expected_camera_contract.items():
                    if key not in values:
                        self._fault(
                            'camera publication contract key is missing: %s'
                            % key)
                        continue
                    actual = values[key]
                    if actual.lower() != expected.lower():
                        self._fault(
                            'camera publication contract %s=%s expected %s'
                            % (key, actual, expected))
                try:
                    actual_packet_size = int(
                        values.get('gv_packet_size_configured_bytes', ''))
                except (TypeError, ValueError):
                    self._fault(
                        'camera GVSP packet-size readback is missing/non-integer')
                else:
                    minimum_packet_size = (
                        self.args.expected_minimum_camera_packet_size)
                    if actual_packet_size < minimum_packet_size:
                        self._fault(
                            'camera GVSP packet-size readback %d is below %d'
                            % (actual_packet_size, minimum_packet_size))
                try:
                    prepared = int(values.get('prepared_frames', ''))
                    enqueued = int(values.get('enqueued_frames', ''))
                    published = int(values.get('published_pairs', ''))
                except (TypeError, ValueError):
                    self._fault(
                        'camera publication counters are missing/non-integer')
                else:
                    if not 0 <= published <= enqueued <= prepared:
                        self._fault(
                            'camera publication counters violate '
                            'published<=enqueued<=prepared: %d/%d/%d' %
                            (published, enqueued, prepared))
                try:
                    dropped = int(values.get('dropped_triggers', ''))
                    recoverable = int(values.get(
                        'recoverable_camera_gaps', ''))
                    maximum_consecutive = int(values.get(
                        'recoverable_gap_max_consecutive_observed', ''))
                except (TypeError, ValueError):
                    self._fault(
                        'camera recoverable-gap counters are missing/'
                        'non-integer')
                else:
                    if dropped != recoverable:
                        self._fault(
                            'camera dropped_triggers=%d differs from '
                            'recoverable_camera_gaps=%d' %
                            (dropped, recoverable))
                epoch_text = values.get('acquisition_epoch')
                if epoch_text is not None:
                    try:
                        epoch = int(epoch_text)
                        if self.acquisition_epoch is None:
                            self.acquisition_epoch = epoch
                        elif epoch != self.acquisition_epoch:
                            self._fault(
                                'camera acquisition_epoch changed from %d '
                                'to %d' % (self.acquisition_epoch, epoch))
                        if (self.association_acquisition_epoch is not None
                                and epoch
                                != self.association_acquisition_epoch):
                            self._fault(
                                'camera diagnostic acquisition_epoch does '
                                'not match associations')
                    except ValueError:
                        self._fault('invalid acquisition_epoch=%s' %
                                    epoch_text)
            if item.level >= DiagnosticStatus.ERROR:
                self._fault('%s reported ERROR: %s' %
                            (item.name, item.message))

    def _nearest_frame_start_delta_ms(self):
        if not self.camera_stamps or not self.lidar_stamps:
            return None
        camera_ns = self.camera_stamps[-1]
        lidar_ns = min(self.lidar_stamps,
                       key=lambda value: abs(value - camera_ns))
        return (lidar_ns - camera_ns) / 1e6

    def _imu_transport_healthy(self):
        return (
            bool(self.imu_diag)
            and self.imu_diag.get('serial_worker_alive') == 'true'
            and self.imu_diag.get('serial_worker_fault', '') == ''
            and self.imu_diag.get('time_fault', '') == '')

    def _aux_sensors_ready(self, now_ns=None,
                           allow_imu_frame_gap=False):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        imu_recent = (
            self.last_imu_receive_ns is not None
            and now_ns - self.last_imu_receive_ns
            <= int(self.args.imu_timeout_s * 1e9))
        imu_ready = (
            self.imu_messages >= 2
            and (imu_recent or (
                allow_imu_frame_gap and self._imu_transport_healthy())))
        return (
            imu_ready
            and self.gnss_nav_messages >= 2
            and self.gnss_rmc_messages >= 1
            and self.gnss_raw_chunks >= 1
            and all(label in self.gnss_timing
                    and not self.gnss_timing[label]['delivery_backlog']
                    for label in ('GNSS NAV', 'GNSS RMC'))
            and self.last_gnss_nav_receive_ns is not None
            and now_ns - self.last_gnss_nav_receive_ns
            <= int(self.args.gnss_nav_timeout_s * 1e9)
            and self.last_gnss_rmc_receive_ns is not None
            and now_ns - self.last_gnss_rmc_receive_ns
            <= int(self.args.gnss_rmc_timeout_s * 1e9)
            and self.last_gnss_raw_receive_ns is not None
            and now_ns - self.last_gnss_raw_receive_ns
            <= int(self.args.gnss_nav_timeout_s * 1e9)
            and bool(self.imu_diag)
            and bool(self.gnss_diag)
        )

    def _quality_state(self):
        if self.faults:
            return 'INVALID'
        try:
            imu_crc_errors = int(self.imu_diag.get('crc_errors', '0'))
        except (TypeError, ValueError):
            imu_crc_errors = 0
        try:
            imu_time_fault_dropped = int(
                self.imu_diag.get('time_fault_dropped', '0'))
        except (TypeError, ValueError):
            imu_time_fault_dropped = 0
        if (getattr(self, 'runtime_annotations', [])
                or self.recoverable_camera_gaps
                or self.recoverable_camera_schedule_gaps
                or getattr(self, 'unassociated_camera_frames', 0)
                or self.recoverable_lidar_gaps
                or self.recoverable_imu_gaps
                or imu_crc_errors
                or imu_time_fault_dropped):
            return 'VALIDATED_WITH_GAPS'
        return 'VALIDATED'

    def _status_payload(self):
        return {
            'schema_version': GUARD_SCHEMA_VERSION,
            'terminal': self.terminal,
            'clean_shutdown': self.clean_shutdown,
            'updated_utc': time.strftime(
                '%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'capture_started': self.capture_started,
            'camera_ready': self.ready,
            'faults': list(self.faults),
            'runtime_fault_policy': 'annotate_and_continue',
            'runtime_annotations': list(self.runtime_annotations),
            'runtime_annotation_events': getattr(
                self, 'runtime_annotation_events', 0),
            'runtime_annotations_truncated': getattr(
                self, 'runtime_annotations_truncated', 0),
            'quality_state': self._quality_state(),
            'recoverable_camera_gaps': self.recoverable_camera_gaps,
            'recoverable_camera_schedule_gaps': (
                self.recoverable_camera_schedule_gaps),
            'unassociated_camera_frames': self.unassociated_camera_frames,
            'recoverable_camera_total_gaps': (
                self.recoverable_camera_gaps
                + self.recoverable_camera_schedule_gaps
                + self.unassociated_camera_frames),
            'recoverable_camera_gap_max_consecutive': (
                self.camera_gap_max_consecutive),
            'resync_matched_frames': self.resync_matched_frames,
            'excluded_camera_trigger_sequences': list(
                self.excluded_camera_sequences),
            'excluded_camera_trigger_sequences_truncated': (
                self.excluded_camera_sequences_truncated),
            'excluded_camera_schedule_slots': list(
                self.excluded_camera_schedule_slots),
            'excluded_camera_schedule_slots_truncated': (
                self.excluded_camera_schedule_slots_truncated),
            'unassociated_camera_frame_ids': list(
                self.unassociated_camera_frame_ids),
            'unassociated_camera_frame_ids_truncated': (
                self.unassociated_camera_frame_ids_truncated),
            'expired_pending_trigger_events': self.expired_pending_events,
            'expired_pending_associations': (
                self.expired_pending_associations),
            'recoverable_lidar_gaps': self.recoverable_lidar_gaps,
            'recoverable_lidar_gap_max_consecutive': (
                self.lidar_gap_max_consecutive),
            'recoverable_imu_gaps': self.recoverable_imu_gaps,
            'recoverable_imu_missing_samples': (
                self.recoverable_imu_missing_samples),
            'recoverable_imu_maximum_source_gap_s': round(
                self.recoverable_imu_max_gap_s, 9),
            'imu_bad_frame_policy': 'drop_crc_bad_frame_and_continue',
            'trigger_session_id': self.session_id,
            'trigger_events': self.events,
            'frame_associations': self.associations,
            'matched_frames': self.matched,
            'paired_trigger_association_evidence': self.paired_evidence,
            'pending_unpaired_trigger_events': len(self.pending_events),
            'pending_unpaired_associations': len(
                self.pending_associations),
            'lidar_frames_seen_by_guard': self.lidar_frames,
            'lidar_messages_seen_by_guard': self.lidar_messages_seen,
            'lidar_time_fresh_locked': self.lidar_time_fresh_locked,
            'lidar_time_fresh_streak': self.lidar_fresh_streak,
            'lidar_time_fresh_required_frames': LIDAR_FRESH_LOCK_FRAMES,
            'startup_lidar_quarantined_frames': (
                self.startup_lidar_quarantined_frames),
            'startup_lidar_discontinuities': (
                self.startup_lidar_discontinuities),
            'startup_lidar_max_abs_age_ms': round(
                self.startup_lidar_max_abs_age_ms, 3),
            'lidar_last_signed_age_ms': (
                None if self.last_lidar_signed_age_ms is None else round(
                    self.last_lidar_signed_age_ms, 3)),
            'lidar_callback_interval_max_ms': round(
                self.lidar_callback_interval_max_ms, 3),
            'lidar_delivery_backlog_active': (
                self.lidar_delivery_backlog_active),
            'lidar_delivery_backlog_events': (
                self.lidar_delivery_backlog_events),
            'lidar_delivery_backlog_frames': (
                self.lidar_delivery_backlog_frames),
            'lidar_delivery_backlog_max_frames': (
                self.lidar_delivery_backlog_max_frames),
            'lidar_delivery_backlog_peak_age_ms': round(
                self.lidar_delivery_backlog_peak_age_ms, 3),
            'lidar_delivery_backlog_semantics': (
                'bounded ROS callback catch-up observation; runtime source '
                'stamp/gap anomalies are annotated and capture continues'),
            'trigger_rate_hz': round(rate_hz(self.trigger_times), 4),
            # Header stamps measure the sensor frame cadence. Callback receive
            # times also include executor/DDS scheduling jitter and may arrive
            # in bursts while large PointCloud2/Image samples are serialized.
            'lidar_rate_hz': round(
                median_period_rate_hz(self.lidar_stamps), 4),
            'lidar_rate_semantics': (
                'inverse median adjacent LiDAR header-stamp period'),
            'aux_sensors_ready': self._aux_sensors_ready(
                allow_imu_frame_gap=self.capture_started),
            'imu_messages_seen_by_guard': self.imu_messages,
            'imu_rate_hz': round(
                median_period_rate_hz(self.imu_stamps), 4),
            'imu_maximum_source_gap_s': maximum_gap_s(self.imu_stamps),
            'gnss_nav_messages_seen_by_guard': self.gnss_nav_messages,
            'gnss_nav_rate_hz': round(
                median_period_rate_hz(self.gnss_nav_stamps), 4),
            'gnss_rmc_messages_seen_by_guard': self.gnss_rmc_messages,
            'gnss_rmc_rate_hz': round(
                median_period_rate_hz(self.gnss_rmc_stamps), 4),
            'gnss_raw_chunks_seen_by_guard': self.gnss_raw_chunks,
            'gnss_timing': copy.deepcopy(self.gnss_timing),
            'gnss_timing_semantics': (
                'source age at receiver; delivery age from receiver monotonic '
                'stamp to guard callback; startup backlog waits for fresh data'),
            'gnss_solution_status_counts': dict(
                self.gnss_solution_statuses),
            'gnss_position_type_counts': dict(self.gnss_position_types),
            'gnss_antenna_setup': 'dual_antenna',
            'gnss_nav_crc_policy': (
                'not_evaluated_by_operator_requirement'),
            'lidar_observed_rate_hz': round(
                rate_hz(self.lidar_stamps), 4),
            'lidar_callback_rate_hz': round(
                rate_hz(self.lidar_receive_times), 4),
            'nearest_lidar_frame_start_minus_camera_do3_ms': (
                self._nearest_frame_start_delta_ms()),
            'phase_value_semantics': (
                'nearest LiDAR scan-start minus camera DO3 software stamp; '
                'not exposure-to-point synchronization error'),
            'last_trigger_sequence': self.last_trigger_sequence,
            'last_camera_frame_id': self.last_camera_frame_id,
            'association_continuity_tainted': (
                self.association_continuity_tainted),
            'acquisition_epoch': self.acquisition_epoch,
            'association_acquisition_epoch': (
                self.association_acquisition_epoch),
            'trigger_diagnostics': self.trigger_diag,
            'camera_diagnostics': self.camera_diag,
            'imu_diagnostics': self.imu_diag,
            'gnss_diagnostics': self.gnss_diag,
        }

    def _write_status(self):
        self._last_status_version = self._status_writer.submit(
            copy.deepcopy(self._status_payload()))

    def _flush_status_writer(self):
        if self._last_status_version:
            self._status_writer.wait(self._last_status_version)

    def _close_status_writer(self):
        self._status_writer.close()

    def _compute_clean_shutdown(self):
        now_ns = time.monotonic_ns()
        diagnostic_timeout_ns = int(
            self.args.diagnostic_timeout_s * 1_000_000_000)
        diagnostics_fresh = (
            self.last_trigger_diag_receive_ns is not None
            and self.last_camera_diag_receive_ns is not None
            and self.last_imu_diag_receive_ns is not None
            and self.last_gnss_diag_receive_ns is not None
            and now_ns - self.last_trigger_diag_receive_ns
            <= diagnostic_timeout_ns
            and now_ns - self.last_camera_diag_receive_ns
            <= diagnostic_timeout_ns
            and now_ns - self.last_imu_diag_receive_ns
            <= diagnostic_timeout_ns
            and now_ns - self.last_gnss_diag_receive_ns
            <= diagnostic_timeout_ns
        )
        lidar_fresh = (
            self.last_lidar_receive_ns is not None
            and now_ns - self.last_lidar_receive_ns
            <= int(self.args.lidar_timeout_s * 1_000_000_000)
        )
        try:
            prepared = int(self.camera_diag.get('prepared_frames', ''))
            enqueued = int(self.camera_diag.get('enqueued_frames', ''))
            published = int(self.camera_diag.get('published_pairs', ''))
            published_unassociated = int(self.camera_diag.get(
                'published_unassociated_pairs', ''))
            diagnostic_unmatched = int(self.camera_diag.get(
                'unmatched_frames', ''))
            queue_depth = int(self.camera_diag.get(
                'publish_queue_depth', ''))
            queue_reserved = int(self.camera_diag.get(
                'publish_queue_reserved', ''))
            pipeline_drained = (
                prepared == enqueued == published
                and published_unassociated == self.unassociated_camera_frames
                and diagnostic_unmatched == self.unassociated_camera_frames
                and queue_depth == 0
                and queue_reserved == 0
                and self.camera_diag.get('publish_inflight') == 'false'
                and self.camera_diag.get('publisher_worker_alive') == 'true'
                and self.camera_diag['publish_pipeline_fatal'] == '')
        except (KeyError, TypeError, ValueError):
            pipeline_drained = False
        try:
            diagnostic_missed_schedule_slots = int(
                self.trigger_diag.get('missed_schedule_slots', ''))
        except (TypeError, ValueError):
            diagnostic_missed_schedule_slots = -1
        return (
            self.stop_file.exists()
            and not self.faults
            and self.capture_started
            and self.events >= 2
            and self.associations
            == self.events + self.unassociated_camera_frames
            and self.events == self.paired_evidence
            and self.events == self.matched + self.recoverable_camera_gaps
            and diagnostic_missed_schedule_slots
            == self.recoverable_camera_schedule_gaps
            and not self.pending_events
            and not self.pending_associations
            and lidar_fresh
            and self._aux_sensors_ready(
                now_ns, allow_imu_frame_gap=True)
            and not self.lidar_delivery_backlog_active
            and bool(self.trigger_diag)
            and bool(self.camera_diag)
            and bool(self.imu_diag)
            and bool(self.gnss_diag)
            and diagnostics_fresh
            and pipeline_drained
        )

    def _on_timer(self):
        now_ns = time.monotonic_ns()
        status_error = self._status_writer.check_error()
        if status_error is not None:
            self._fault('guard status writer failed: %s' % status_error)
        if self.capture_started and not self._stopping():
            camera_timeout_ns = int(
                self.args.camera_timeout_s * 1_000_000_000)
            association_timeout_ns = int(
                self.args.association_timeout_s * 1_000_000_000)
            if (self.last_trigger_receive_ns is None
                    or now_ns - self.last_trigger_receive_ns
                    > camera_timeout_ns):
                self._fault('camera trigger-event stream timed out')
            if receive_stream_timed_out(
                    now_ns, self.last_association_receive_ns,
                    self.capture_started_monotonic_ns,
                    association_timeout_ns):
                self._fault('camera association stream timed out')

            if self.last_lidar_receive_ns is None:
                self._fault(
                    'no LiDAR frame received after camera capture began')
            else:
                silence_s = (now_ns - self.last_lidar_receive_ns) / 1e9
                if silence_s > self.args.lidar_timeout_s:
                    self._fault('LiDAR data timeout %.3fs' % silence_s)
            streams = (
                ('GNSS NAV', self.last_gnss_nav_receive_ns,
                 self.args.gnss_nav_timeout_s),
                ('GNSS NAV raw', self.last_gnss_raw_receive_ns,
                 self.args.gnss_nav_timeout_s),
                ('GNSS RMC', self.last_gnss_rmc_receive_ns,
                 self.args.gnss_rmc_timeout_s),
            )
            for label, received_ns, timeout_s in streams:
                if receive_stream_timed_out(
                        now_ns, received_ns,
                        self.capture_started_monotonic_ns,
                        int(timeout_s * 1e9)):
                    self._fault('%s data stream timed out' % label)
            if (self.lidar_delivery_backlog_active
                    and self.lidar_delivery_backlog_started_ns is not None
                    and now_ns - self.lidar_delivery_backlog_started_ns
                    > int(self.args.lidar_timeout_s * 1_000_000_000)):
                self._fault(
                    'LiDAR callback-backlog recovery exceeded %.3fs' %
                    self.args.lidar_timeout_s)

            if len(self.lidar_stamps) >= min(
                    20, self.args.rate_window):
                lidar_rate = median_period_rate_hz(self.lidar_stamps)
                if not (self.args.rate_min_hz <= lidar_rate
                        <= self.args.rate_max_hz):
                    self._fault('LiDAR rate %.3fHz outside [%.3f, %.3f]' % (
                        lidar_rate, self.args.rate_min_hz,
                        self.args.rate_max_hz))
            if len(self.trigger_times) >= min(20, self.args.rate_window):
                trigger_rate = rate_hz(self.trigger_times)
                low = self.args.expected_camera_rate_hz - 0.5
                high = self.args.expected_camera_rate_hz + 0.5
                if not (low <= trigger_rate <= high):
                    self._fault('camera trigger rate %.3fHz outside '
                                '[%.3f, %.3f]' % (trigger_rate, low, high))
            rate_contracts = (
                ('HI14', self.imu_stamps, self.args.imu_rate_min_hz,
                 self.args.imu_rate_max_hz, 50),
                ('GNSS NAV', self.gnss_nav_stamps,
                 self.args.gnss_nav_rate_min_hz,
                 self.args.gnss_nav_rate_max_hz, 10),
                ('GNSS RMC', self.gnss_rmc_stamps,
                 self.args.gnss_rmc_rate_min_hz,
                 self.args.gnss_rmc_rate_max_hz, 5),
            )
            for label, samples, low, high, minimum in rate_contracts:
                if len(samples) >= minimum:
                    observed = median_period_rate_hz(samples)
                    if not low <= observed <= high:
                        self._fault('%s rate %.3fHz outside [%.3f, %.3f]' %
                                    (label, observed, low, high))

            # The camera driver itself enforces its 0.5 s physical
            # trigger/frame association window. This longer guard-side limit
            # only tolerates ROS executor/DDS delivery backlog; terminal
            # counts and pending evidence must still match exactly.
            evidence_timeout_ns = association_timeout_ns
            for key, evidence in list(self.pending_events.items()):
                if (now_ns - evidence['received_monotonic_ns']
                        > evidence_timeout_ns):
                    self._fault('trigger has no matching association: %s/%d'
                                % key)
                    del self.pending_events[key]
                    self.expired_pending_events += 1
            for key, evidence in list(
                    self.pending_associations.items()):
                if (now_ns - evidence['received_monotonic_ns']
                        > evidence_timeout_ns):
                    self._fault('association has no matching trigger: %s/%d'
                                % key)
                    del self.pending_associations[key]
                    self.expired_pending_associations += 1

            diagnostic_timeout_ns = int(
                self.args.diagnostic_timeout_s * 1_000_000_000)
            capture_age_ns = (
                now_ns - self.capture_started_monotonic_ns)
            if capture_age_ns > diagnostic_timeout_ns:
                if (self.last_trigger_diag_receive_ns is None
                        or now_ns - self.last_trigger_diag_receive_ns
                        > diagnostic_timeout_ns):
                    self._fault('ct020_gpio_trigger diagnostics timed out')
                if (self.last_camera_diag_receive_ns is None
                        or now_ns - self.last_camera_diag_receive_ns
                        > diagnostic_timeout_ns):
                    self._fault('ct020_camera_driver diagnostics timed out')
                if (self.last_imu_diag_receive_ns is None
                        or now_ns - self.last_imu_diag_receive_ns
                        > diagnostic_timeout_ns):
                    self._fault('hi14_imu_driver diagnostics timed out')
                if (self.last_gnss_diag_receive_ns is None
                        or now_ns - self.last_gnss_diag_receive_ns
                        > diagnostic_timeout_ns):
                    self._fault('autohar_gnss_receiver diagnostics timed out')

        if self._status_writer.check_error() is None:
            try:
                self._write_status()
            except Exception as exc:
                self._fault('guard status writer failed: %s' % exc)
        if now_ns - self.last_status_print_ns >= 5_000_000_000:
            self.last_status_print_ns = now_ns
            self.get_logger().info(
                'health lidar=%d %.2fHz trigger=%d %.2fHz matched=%d '
                'imu=%d %.2fHz nav=%d %.2fHz rmc=%d %.2fHz faults=%d' % (
                    self.lidar_frames,
                    median_period_rate_hz(self.lidar_stamps),
                    self.events, rate_hz(self.trigger_times), self.matched,
                    self.imu_messages,
                    median_period_rate_hz(self.imu_stamps),
                    self.gnss_nav_messages,
                    median_period_rate_hz(self.gnss_nav_stamps),
                    self.gnss_rmc_messages,
                    median_period_rate_hz(self.gnss_rmc_stamps),
                    len(self.faults)))


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--status-file', required=True)
    parser.add_argument('--fault-file', required=True)
    parser.add_argument('--stop-file', required=True)
    parser.add_argument('--lidar-topic', default='/iv_points')
    parser.add_argument('--lidar-timeout-s', type=float, default=1.0)
    parser.add_argument('--camera-timeout-s', type=float, default=0.5)
    parser.add_argument('--association-timeout-s', type=float, default=3.0)
    parser.add_argument('--diagnostic-timeout-s', type=float, default=7.0)
    parser.add_argument('--imu-timeout-s', type=float, default=0.25)
    parser.add_argument('--gnss-nav-timeout-s', type=float, default=1.0)
    parser.add_argument('--gnss-rmc-timeout-s', type=float, default=2.5)
    parser.add_argument('--imu-rate-min-hz', type=float, default=495.0)
    parser.add_argument('--imu-rate-max-hz', type=float, default=505.0)
    parser.add_argument('--imu-max-gap-s', type=float, default=0.003)
    parser.add_argument('--gnss-nav-rate-min-hz', type=float, default=4.0)
    parser.add_argument('--gnss-nav-rate-max-hz', type=float, default=6.0)
    parser.add_argument('--gnss-rmc-rate-min-hz', type=float, default=0.5)
    parser.add_argument('--gnss-rmc-rate-max-hz', type=float, default=1.5)
    parser.add_argument('--rate-min-hz', type=float, default=8.5)
    parser.add_argument('--rate-max-hz', type=float, default=11.5)
    parser.add_argument('--expected-camera-rate-hz', type=float, default=10.0)
    parser.add_argument('--rate-window', type=int, default=50)
    parser.add_argument('--max-sensor-age-s', type=float, default=2.0)
    parser.add_argument('--max-lateness-us', type=int, default=10000)
    parser.add_argument('--gpio-chip', default='gpiochip1')
    parser.add_argument('--gpio-line', type=int, default=9)
    parser.add_argument('--expected-cpu-affinity', type=int, default=7)
    parser.add_argument('--expected-publish-queue-depth', type=int, default=16)
    parser.add_argument(
        '--expected-aravis-socket-buffer-bytes', type=int,
        default=8 * 1024 * 1024)
    parser.add_argument(
        '--expected-camera-packet-size', type=int, default=0)
    parser.add_argument(
        '--expected-minimum-camera-packet-size', type=int, default=7000)
    parser.add_argument(
        '--expected-camera-rmw', default='rmw_fastrtps_cpp')
    parser.add_argument(
        '--expected-camera-publication-mode', default='ASYNCHRONOUS')
    parser.add_argument(
        '--expected-fastdds-use-qos-from-xml', default='0')
    args = parser.parse_args(argv)
    if args.camera_timeout_s <= 0.0:
        parser.error('--camera-timeout-s must be positive')
    if min(args.imu_timeout_s, args.gnss_nav_timeout_s,
           args.gnss_rmc_timeout_s, args.imu_max_gap_s) <= 0.0:
        parser.error('sensor timeouts and IMU maximum gap must be positive')
    for label, low, high in (
            ('IMU', args.imu_rate_min_hz, args.imu_rate_max_hz),
            ('GNSS NAV', args.gnss_nav_rate_min_hz,
             args.gnss_nav_rate_max_hz),
            ('GNSS RMC', args.gnss_rmc_rate_min_hz,
             args.gnss_rmc_rate_max_hz)):
        if not 0.0 < low <= high:
            parser.error('%s rate limits are invalid' % label)
    if not (args.camera_timeout_s <= args.association_timeout_s <= 3.0):
        parser.error(
            '--association-timeout-s must be >= camera timeout and <= 3.0')
    if args.expected_cpu_affinity < 0:
        parser.error('--expected-cpu-affinity must be non-negative')
    if not 1 <= args.expected_publish_queue_depth <= 64:
        parser.error('--expected-publish-queue-depth must be in [1, 64]')
    if not 1_048_576 <= args.expected_aravis_socket_buffer_bytes <= (
            64 * 1024 * 1024):
        parser.error(
            '--expected-aravis-socket-buffer-bytes must be in '
            '[1048576, 67108864]')
    if args.expected_camera_packet_size < 0:
        parser.error('--expected-camera-packet-size must be >= 0')
    if not 1500 <= args.expected_minimum_camera_packet_size <= 8000:
        parser.error(
            '--expected-minimum-camera-packet-size must be in [1500, 8000]')
    return args


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    rclpy.init(args=None)
    node = CaptureGuard(args)
    exit_code = 0
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        # The supervisor creates the stop file before signalling this process.
        # rclpy's signal handler may already have shut down the context, which
        # is an expected stop path. An unsolicited context shutdown remains a
        # fail-closed terminal condition.
        if not node._stopping():
            exit_code = 1
            reason = 'guard ROS context shut down before stop was requested'
            if reason not in node.faults:
                node.faults.append(reason)
            print(reason, file=sys.stderr)
    except RCLError as exc:
        # Humble may raise RCLError from executor wait-set construction after
        # launch has already shut down the context. It is expected only when
        # the supervisor stop file exists and the context is actually closed.
        if not expected_rcl_context_shutdown(
                node._stopping(), node.context.ok()):
            exit_code = 1
            reason = 'guard unhandled exception: %s: %s' % (
                type(exc).__name__, exc)
            try:
                node._fault(reason)
            except Exception:
                if reason not in node.faults:
                    node.faults.append(reason)
                print(reason, file=sys.stderr)
    except Exception as exc:
        exit_code = 1
        reason = 'guard unhandled exception: %s: %s' % (
            type(exc).__name__, exc)
        try:
            node._fault(reason)
        except Exception:
            if reason not in node.faults:
                node.faults.append(reason)
            print(reason, file=sys.stderr)
    finally:
        node.terminal = True
        node.clean_shutdown = False
        clean_candidate = False
        try:
            clean_candidate = node._compute_clean_shutdown()
        except Exception as exc:
            reason = 'failed to evaluate clean shutdown: %s: %s' % (
                type(exc).__name__, exc)
            if reason not in node.faults:
                node.faults.append(reason)
            exit_code = 1
            print(reason, file=sys.stderr)

        # Persist a terminal-but-unclean state before releasing ROS resources.
        # If teardown is interrupted, the validator must never accept the stale
        # pre-teardown snapshot as a clean capture.
        try:
            node._write_status()
            node._flush_status_writer()
        except Exception as exc:
            reason = (
                'failed to write provisional terminal guard status: %s' %
                exc)
            if reason not in node.faults:
                node.faults.append(reason)
            exit_code = 1
            print(reason, file=sys.stderr)

        try:
            node.destroy_node()
        except Exception as exc:
            reason = 'failed to destroy guard node: %s: %s' % (
                type(exc).__name__, exc)
            if reason not in node.faults:
                node.faults.append(reason)
            exit_code = 1
            print(reason, file=sys.stderr)
        try:
            rclpy.try_shutdown()
        except Exception as exc:
            reason = 'failed to shut down rclpy: %s: %s' % (
                type(exc).__name__, exc)
            if reason not in node.faults:
                node.faults.append(reason)
            exit_code = 1
            print(reason, file=sys.stderr)

        node.clean_shutdown = bool(clean_candidate and not node.faults)
        try:
            node._write_status()
            node._flush_status_writer()
        except Exception as exc:
            node.clean_shutdown = False
            exit_code = 1
            print('failed to write final terminal guard status: %s' % exc,
                  file=sys.stderr)
        try:
            node._close_status_writer()
        except Exception as exc:
            node.clean_shutdown = False
            exit_code = 1
            print('failed to close guard status writer: %s' % exc,
                  file=sys.stderr)
    if node.faults or not node.clean_shutdown:
        exit_code = 1
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
