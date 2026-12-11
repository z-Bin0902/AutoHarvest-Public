# -*- coding: utf-8 -*-
"""J501 DO3 camera trigger generator using the libgpiod 1.x C API.

The GPIO worker is scheduled from CLOCK_MONOTONIC absolute deadlines. Each
successful rising edge is timestamped from CLOCK_REALTIME immediately after
gpiod_line_set_value() returns. This is a software command-completion stamp;
it is not a hardware capture of the electrical edge or exposure.
"""

from collections import deque
import ctypes
import ctypes.util
import errno
from fractions import Fraction
import os
import queue
import threading
import time
import uuid

from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from hikrobot_ct020_interfaces.msg import TriggerEvent
import rclpy
from rclpy.executors import ExternalShutdownException
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import Bool
from std_srvs.srv import SetBool


CLOCK_MONOTONIC = time.CLOCK_MONOTONIC
CLOCK_REALTIME = time.CLOCK_REALTIME
TIMER_ABSTIME = 1
ALLOWED_FREQUENCIES = (10, 15, 20, 30)


def _time_msg(ns):
    msg = Time()
    msg.sec = int(ns // 1_000_000_000)
    msg.nanosec = int(ns % 1_000_000_000)
    return msg


class _Timespec(ctypes.Structure):
    _fields_ = [('tv_sec', ctypes.c_long), ('tv_nsec', ctypes.c_long)]


class _AbsoluteSleeper:
    """clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME) wrapper."""

    def __init__(self):
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.clock_nanosleep.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_Timespec),
            ctypes.c_void_p,
        ]
        self._libc.clock_nanosleep.restype = ctypes.c_int

    def until(self, deadline_ns, stop_event=None):
        """Sleep to an absolute deadline with optional 50 ms stop checks."""
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            sleep_deadline_ns = int(deadline_ns)
            if stop_event is not None:
                now_ns = time.clock_gettime_ns(CLOCK_MONOTONIC)
                if now_ns >= deadline_ns:
                    return True
                sleep_deadline_ns = min(deadline_ns, now_ns + 50_000_000)
            ts = _Timespec(
                int(sleep_deadline_ns // 1_000_000_000),
                int(sleep_deadline_ns % 1_000_000_000),
            )
            rc = self._libc.clock_nanosleep(
                CLOCK_MONOTONIC, TIMER_ABSTIME, ctypes.byref(ts), None)
            if rc == 0:
                if sleep_deadline_ns >= deadline_ns:
                    return True
                continue
            if rc == errno.EINTR:
                continue
            raise OSError(rc, 'clock_nanosleep: %s' % os.strerror(rc))


class _GpiodOutput:
    """Own one line through the installed libgpiod 1.x ABI."""

    def __init__(self, chip_name, offset, consumer, idle_value):
        soname = ctypes.util.find_library('gpiod') or 'libgpiod.so.2'
        self._lib = ctypes.CDLL(soname, use_errno=True)
        self._bind()
        self._chip = None
        self._line = None
        self._idle = int(idle_value)
        self._requested = False
        self._idle_confirmed = False
        self._last_close_error = ''

        encoded = chip_name.encode('utf-8')
        ctypes.set_errno(0)
        if '/' in chip_name:
            self._chip = self._lib.gpiod_chip_open(encoded)
        else:
            self._chip = self._lib.gpiod_chip_open_by_name(encoded)
        if not self._chip:
            raise self._oserror('open %s' % chip_name)

        ctypes.set_errno(0)
        self._line = self._lib.gpiod_chip_get_line(self._chip, int(offset))
        if not self._line:
            code = ctypes.get_errno() or errno.EIO
            self.close()
            raise OSError(
                code, 'get line %d: %s' % (offset, os.strerror(code)))

        ctypes.set_errno(0)
        rc = self._lib.gpiod_line_request_output(
            self._line, consumer.encode('utf-8'), self._idle)
        if rc < 0:
            err = self._oserror('request line %d' % offset)
            self.close()
            raise err
        self._requested = True
        self._idle_confirmed = True

    def _bind(self):
        lib = self._lib
        lib.gpiod_chip_open.argtypes = [ctypes.c_char_p]
        lib.gpiod_chip_open.restype = ctypes.c_void_p
        lib.gpiod_chip_open_by_name.argtypes = [ctypes.c_char_p]
        lib.gpiod_chip_open_by_name.restype = ctypes.c_void_p
        lib.gpiod_chip_get_line.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.gpiod_chip_get_line.restype = ctypes.c_void_p
        lib.gpiod_line_request_output.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.gpiod_line_request_output.restype = ctypes.c_int
        lib.gpiod_line_set_value.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.gpiod_line_set_value.restype = ctypes.c_int
        lib.gpiod_line_release.argtypes = [ctypes.c_void_p]
        lib.gpiod_line_release.restype = None
        lib.gpiod_chip_close.argtypes = [ctypes.c_void_p]
        lib.gpiod_chip_close.restype = None

    @staticmethod
    def _oserror(action):
        code = ctypes.get_errno() or errno.EIO
        return OSError(code, '%s: %s' % (action, os.strerror(code)))

    def set_value(self, value):
        if not self._line:
            raise RuntimeError('GPIO line is closed')
        ctypes.set_errno(0)
        if self._lib.gpiod_line_set_value(self._line, int(value)) < 0:
            raise self._oserror('set GPIO=%d' % int(value))
        self._idle_confirmed = int(value) == self._idle

    @property
    def last_close_error(self):
        return self._last_close_error

    def close(self, force_idle=False):
        """Release the line and report whether idle was confirmed first."""
        self._last_close_error = ''
        idle_confirmed = self._idle_confirmed
        if self._line:
            if self._requested and (force_idle or not idle_confirmed):
                try:
                    self.set_value(self._idle)
                    idle_confirmed = True
                except Exception as exc:
                    idle_confirmed = False
                    self._last_close_error = str(exc)
            try:
                self._lib.gpiod_line_release(self._line)
            except Exception as exc:
                idle_confirmed = False
                if not self._last_close_error:
                    self._last_close_error = 'release line: %s' % exc
            self._line = None
            self._requested = False
        if self._chip:
            try:
                self._lib.gpiod_chip_close(self._chip)
            except Exception as exc:
                if not self._last_close_error:
                    self._last_close_error = 'close chip: %s' % exc
            self._chip = None
        self._idle_confirmed = idle_confirmed
        return idle_confirmed


class GpioTriggerNode(Node):

    def _declare_static_parameter(self, name, default):
        descriptor = ParameterDescriptor(
            read_only=True,
            description='Static while the GPIO worker owns DO3',
        )
        return self.declare_parameter(
            name, default, descriptor=descriptor).value

    def __init__(self):
        super().__init__('ct020_gpio_trigger')
        p = self._declare_static_parameter
        self.frequency_hz = float(p('frequency_hz', 10.0))
        self.pulse_width_us = int(p('pulse_width_us', 1000))
        self.max_lateness_us = int(p('max_lateness_us', 10000))
        self.gpio_chip = str(p('gpio_chip', 'gpiochip1'))
        self.gpio_line = int(p('gpio_line', 9))
        self.idle_value = int(p('idle_value', 0))
        self.active_value = int(p('active_value', 1))
        self.source_id = str(p('source_id', 'ct020_line0'))
        self.event_topic = str(
            p('event_topic', '/camera/trigger_event'))
        self.ready_topic = str(
            p('camera_ready_topic', '/camera/hardware_trigger_ready'))
        self.require_camera_ready = bool(
            p('require_camera_ready', True))
        self.start_enabled = bool(p('start_enabled', True))
        self.start_delay_s = float(p('start_delay_s', 0.25))
        self.diag_period_s = float(p('diag_period_s', 1.0))
        self.clock_step_threshold_ns = int(
            p('clock_step_threshold_ns', 5_000_000))
        self.cpu_affinity = int(p('cpu_affinity', -1))
        self.supervisor_stop_file = str(p('supervisor_stop_file', ''))
        self.guard_fault_file = str(p('guard_fault_file', ''))
        self.continue_on_runtime_faults = bool(
            p('continue_on_runtime_faults', False))
        self.recovery_retry_s = float(p('recovery_retry_s', 1.0))
        event_queue_depth = int(p('event_queue_depth', 256))
        self._validate(event_queue_depth)

        event_qos = QoSProfile(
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
        self.pub_event = self.create_publisher(
            TriggerEvent, self.event_topic, event_qos)
        self.pub_diag = self.create_publisher(
            DiagnosticArray, '/diagnostics', 10)
        self.sub_ready = self.create_subscription(
            Bool, self.ready_topic, self._on_camera_ready, ready_qos)
        self.srv_enable = self.create_service(
            SetBool, '/camera/trigger/set_enabled', self._on_enable)

        self._session_id = uuid.uuid4().hex
        self._event_queue = queue.Queue(maxsize=event_queue_depth)
        self._state_cv = threading.Condition()
        self._camera_ready = not self.require_camera_ready
        self._camera_ready_was_true = self._camera_ready
        self._enabled = self.start_enabled
        self._trigger_inhibit_latched = False
        self._trigger_inhibit_reason = ''
        self._stop = threading.Event()
        self._edge_in_progress = False
        self._line_low_confirmed = True
        self._worker_exited = False
        self._destroy_started = False
        self._stats_lock = threading.Lock()
        self._gpio_claimed = False
        self._gpio_state = None
        self._fatal_error = ''
        self._runtime_fault_count = 0
        self._last_runtime_fault = ''
        self._recover_requested = False
        self._resume_after_fault = False
        self._successful_edges = 0
        self._missed_slots = 0
        self._schedule_skip_events = 0
        self._last_schedule_skip_overrun_ns = 0
        self._max_schedule_skip_overrun_ns = 0
        self._last_skipped_schedule_slot = 0
        self._high_errors = 0
        self._low_errors = 0
        self._queue_overflows = 0
        self._event_publish_errors = 0
        self._unpublished_events = 0
        self._clock_steps = 0
        self._affinity_applied = -1
        self._last_edge_mono_ns = 0
        self._last_edge_rt_ns = 0
        self._last_edge_deadline_ns = 0
        self._last_timestamp_uncertainty_ns = 0
        self._arm_count = 0
        self._last_arm_start_overrun_ns = 0
        self._max_arm_start_overrun_ns = 0
        self._lateness_window = deque(maxlen=1024)
        self._set_duration_window = deque(maxlen=1024)
        self._timestamp_uncertainty_window = deque(maxlen=1024)
        self._pulse_width_window = deque(maxlen=1024)
        self._period_window = deque(maxlen=1024)

        self._event_guard = self.create_guard_condition(self._drain_events)
        self._diag_timer = self.create_timer(
            self.diag_period_s, self._publish_diag)
        self._thread = threading.Thread(
            target=self._gpio_worker, name='ct020-gpio-trigger', daemon=False)
        self._thread.start()
        self.get_logger().info(
            'DO3 trigger: %s line=%d idle=%d active=%d freq=%.0fHz '
            'pulse=%dus max_late=%dus session=%s ready_gate=%s cpu=%d'
            % (self.gpio_chip, self.gpio_line, self.idle_value,
               self.active_value, self.frequency_hz, self.pulse_width_us,
               self.max_lateness_us, self._session_id,
               self.require_camera_ready,
               self.cpu_affinity))

    def _validate(self, event_queue_depth):
        rounded = int(round(self.frequency_hz))
        if (abs(self.frequency_hz - rounded) > 1e-9
                or rounded not in ALLOWED_FREQUENCIES):
            raise ValueError(
                'frequency_hz must be one of %s' % (ALLOWED_FREQUENCIES,))
        self.frequency_hz = float(rounded)
        period_us = 1_000_000.0 / self.frequency_hz
        if self.pulse_width_us < 100 or self.pulse_width_us >= period_us / 2:
            raise ValueError(
                'pulse_width_us must be >=100 and < half period (%.1fus)'
                % (period_us / 2))
        if (self.max_lateness_us < 100
                or self.max_lateness_us >= period_us / 2):
            raise ValueError(
                'max_lateness_us must be >=100 and < half period (%.1fus)'
                % (period_us / 2))
        if self.gpio_chip not in ('gpiochip1', '/dev/gpiochip1'):
            raise ValueError('only approved DO3 chip gpiochip1 is allowed')
        if self.gpio_line != 9:
            raise ValueError('only approved J25 DO3 line 9 is allowed')
        if (self.idle_value, self.active_value) != (0, 1):
            raise ValueError(
                'validated polarity is fixed: idle_value=0 active_value=1')
        if not 0.0 <= self.start_delay_s <= 10.0:
            raise ValueError('start_delay_s must be in [0, 10]')
        if self.diag_period_s <= 0:
            raise ValueError('diag_period_s must be > 0')
        if self.clock_step_threshold_ns <= 0:
            raise ValueError('clock_step_threshold_ns must be > 0')
        if event_queue_depth < 32:
            raise ValueError('event_queue_depth must be >= 32')
        if self.cpu_affinity < -1:
            raise ValueError('cpu_affinity must be -1 or an allowed CPU index')
        if not 0.1 <= self.recovery_retry_s <= 10.0:
            raise ValueError('recovery_retry_s must be in [0.1, 10.0]')

    def _on_camera_ready(self, msg):
        value = bool(msg.data)
        paused_for_recovery = False
        with self._state_cv:
            changed = value != self._camera_ready
            self._camera_ready = value
            if value:
                self._camera_ready_was_true = True
            elif self.require_camera_ready and self._camera_ready_was_true:
                if getattr(self, 'continue_on_runtime_faults', False):
                    paused_for_recovery = True
                else:
                    self._latch_trigger_inhibit_locked(
                        'camera trigger readiness dropped after READY')
            self._state_cv.notify_all()
        if changed:
            self.get_logger().info(
                'camera trigger readiness: %s'
                % ('READY' if value else 'NOT_READY'))
        if paused_for_recovery:
            self.get_logger().warning(
                'camera readiness dropped; DO3 paused until READY recovers')

    def _on_enable(self, request, response):
        requested = bool(request.data)
        with self._state_cv:
            if requested:
                if self._trigger_inhibit_latched:
                    response.success = False
                    response.message = (
                        'cannot enable trigger in this session: %s' %
                        self._trigger_inhibit_reason)
                elif self._fatal_error:
                    response.success = False
                    response.message = (
                        'cannot enable trigger: %s' % self._fatal_error)
                elif self._stop.is_set() or self._worker_exited:
                    response.success = False
                    response.message = (
                        'cannot enable trigger: worker is stopped')
                else:
                    self._enabled = True
                    self._state_cv.notify_all()
                    response.success = True
                    response.message = 'trigger enabled'
            else:
                self._enabled = False
                self._resume_after_fault = False
                self._state_cv.notify_all()
                while self._edge_in_progress and not self._worker_exited:
                    self._state_cv.wait()
                response.success = self._line_low_confirmed
                if self._line_low_confirmed:
                    response.message = 'trigger disabled; DO3 low confirmed'
                else:
                    response.message = (
                        'trigger disabled but DO3 low was not confirmed')
        if response.success:
            self.get_logger().info(response.message)
        else:
            self.get_logger().error(response.message)
        return response

    def _armed_locked(self):
        return (self._enabled
                and not self._trigger_inhibit_latched
                and (self._camera_ready or not self.require_camera_ready))

    def _latch_trigger_inhibit_locked(self, reason):
        first_latch = not self._trigger_inhibit_latched
        if first_latch:
            self._trigger_inhibit_latched = True
            self._trigger_inhibit_reason = str(reason)
        self._enabled = False
        self._state_cv.notify_all()
        return first_latch

    def _external_inhibit_reason(self):
        if (not getattr(self, 'continue_on_runtime_faults', False)
                and self.guard_fault_file
                and os.path.isfile(self.guard_fault_file)
                and os.path.getsize(self.guard_fault_file) > 0):
            return 'capture guard fault file is non-empty'
        if (self.supervisor_stop_file
                and os.path.exists(self.supervisor_stop_file)):
            return 'capture supervisor stop file exists'
        return ''

    def _poll_external_inhibit(self):
        try:
            reason = self._external_inhibit_reason()
        except OSError as exc:
            reason = 'cannot inspect capture inhibit files: %s' % exc
        if not reason:
            return False
        with self._state_cv:
            first_latch = self._latch_trigger_inhibit_locked(reason)
        if first_latch:
            self.get_logger().warning(
                'trigger inhibited for the rest of this session: %s' %
                reason)
        return True

    def _armed(self):
        with self._state_cv:
            return self._armed_locked()

    def _wait_until_armed(self):
        with self._state_cv:
            while not self._stop.is_set():
                if self._recover_requested:
                    return False
                if self._armed_locked():
                    return True
                self._state_cv.wait(timeout=0.5)
        return False

    def _arm_epoch_after_delay(self, sleeper):
        # Startup latency precedes the periodic epoch, so it must not be
        # counted as a missed schedule slot.
        not_before_ns = (
            time.clock_gettime_ns(CLOCK_MONOTONIC)
            + int(self.start_delay_s * 1_000_000_000))
        if not sleeper.until(not_before_ns, self._stop):
            return None
        if self._stop.is_set() or not self._armed():
            return None
        wake_ns = time.clock_gettime_ns(CLOCK_MONOTONIC)
        overrun_ns = max(0, wake_ns - not_before_ns)
        with self._stats_lock:
            self._arm_count += 1
            self._last_arm_start_overrun_ns = overrun_ns
            self._max_arm_start_overrun_ns = max(
                self._max_arm_start_overrun_ns, overrun_ns)
        return time.clock_gettime_ns(CLOCK_MONOTONIC)

    def _set_fatal(self, text):
        continue_on_faults = getattr(
            self, 'continue_on_runtime_faults', False)
        with self._state_cv:
            first_error = not self._fatal_error
            if first_error:
                self._fatal_error = text
                if continue_on_faults:
                    self._runtime_fault_count += 1
                    self._last_runtime_fault = str(text)
            if continue_on_faults:
                self._resume_after_fault = (
                    self._resume_after_fault or self._enabled)
                self._recover_requested = True
            self._enabled = False
            if not continue_on_faults:
                self._stop.set()
            self._state_cv.notify_all()
        if first_error:
            suffix = ('; retrying GPIO while capture continues'
                      if continue_on_faults else '')
            self.get_logger().error(str(text) + suffix)

    def _gpio_worker(self):
        while not self._stop.is_set():
            self._gpio_worker_once()
            if (self._stop.is_set()
                    or not getattr(
                        self, 'continue_on_runtime_faults', False)):
                return
            with self._state_cv:
                if not self._recover_requested:
                    return
                self._recover_requested = False
            if self._stop.wait(self.recovery_retry_s):
                return
            with self._state_cv:
                # Read this after the wait so an explicit disable issued during
                # recovery always wins over the earlier auto-resume request.
                resume_after_fault = self._resume_after_fault
                self._resume_after_fault = False
                self._fatal_error = ''
                self._worker_exited = False
                self._enabled = resume_after_fault
                self._state_cv.notify_all()
            self.get_logger().warning(
                'retrying DO3 claim after runtime fault; previous enabled=%s'
                % str(resume_after_fault).lower())

    def _next_trigger_identities(self):
        with self._stats_lock:
            sequence = int(self._successful_edges)
            global_slot = max(
                sequence + int(self._missed_slots) + 1,
                int(self._last_skipped_schedule_slot) + 1)
        return sequence, global_slot

    def _gpio_worker_once(self):
        line = None
        sleeper = _AbsoluteSleeper()
        freq = Fraction(str(self.frequency_hz))
        deadline_num = 1_000_000_000 * freq.denominator
        deadline_den = freq.numerator
        pulse_ns = self.pulse_width_us * 1000
        max_lateness_ns = self.max_lateness_us * 1000
        # A hardware retry stays in the same trigger session. Continue both
        # identities so the camera can immediately resynchronize instead of
        # rejecting restarted sequence/slot numbers as duplicates.
        sequence, global_slot = self._next_trigger_identities()
        low_confirmed = True
        gpio_was_claimed = False
        pending_fatal = ''

        try:
            if self.cpu_affinity >= 0:
                allowed = os.sched_getaffinity(0)
                if self.cpu_affinity not in allowed:
                    raise ValueError(
                        'CPU %d not in allowed affinity %s'
                        % (self.cpu_affinity, sorted(allowed)))
                os.sched_setaffinity(0, {self.cpu_affinity})
                with self._stats_lock:
                    self._affinity_applied = self.cpu_affinity
            line = _GpiodOutput(
                self.gpio_chip, self.gpio_line, 'ct020_gpio_trigger',
                self.idle_value)
            gpio_was_claimed = True
            low_confirmed = True
            with self._stats_lock:
                self._gpio_claimed = True
                self._gpio_state = self.idle_value
            with self._state_cv:
                self._line_low_confirmed = True
                self._state_cv.notify_all()

            while not self._stop.is_set():
                if not self._wait_until_armed():
                    break
                epoch_ns = self._arm_epoch_after_delay(sleeper)
                if epoch_ns is None:
                    continue
                local_slot = 0
                with self._stats_lock:
                    self._last_edge_mono_ns = 0
                    self._last_edge_rt_ns = 0
                    self._last_edge_deadline_ns = 0
                    self._last_timestamp_uncertainty_ns = 0

                while not self._stop.is_set() and self._armed():
                    deadline_ns = (
                        epoch_ns + (local_slot * deadline_num) // deadline_den)
                    if not sleeper.until(deadline_ns, self._stop):
                        break
                    # Check local fail-closed evidence immediately before each
                    # rising edge; do not wait for ROS CLI service discovery.
                    if (self._poll_external_inhibit()
                            or self._stop.is_set() or not self._armed()):
                        break

                    now_ns = time.clock_gettime_ns(CLOCK_MONOTONIC)
                    if now_ns - deadline_ns > max_lateness_ns:
                        overrun_ns = now_ns - deadline_ns
                        first_future = (
                            (max(0, now_ns - epoch_ns) * deadline_den
                             + deadline_num - 1) // deadline_num)
                        if first_future <= local_slot:
                            first_future = local_slot + 1
                        skipped = int(first_future - local_slot)
                        first_skipped_slot = global_slot
                        local_slot = int(first_future)
                        global_slot += skipped
                        self._record_schedule_skip(
                            first_skipped_slot, skipped, overrun_ns)
                        continue

                    assert_error = None
                    stale_at_assert = False
                    before_mono_ns = 0
                    edge_rt_ns = 0
                    edge_mono_ns = 0
                    with self._state_cv:
                        if self._stop.is_set() or not self._armed_locked():
                            break
                        before_mono_ns = time.clock_gettime_ns(
                            CLOCK_MONOTONIC)
                        if before_mono_ns - deadline_ns > max_lateness_ns:
                            stale_at_assert = True
                        else:
                            self._edge_in_progress = True
                            self._line_low_confirmed = False
                            low_confirmed = False
                            try:
                                line.set_value(self.active_value)
                            except Exception as exc:
                                assert_error = exc
                            if assert_error is None:
                                # Requirement: CLOCK_REALTIME is the first
                                # userspace clock sample after set succeeds.
                                edge_rt_ns = time.clock_gettime_ns(
                                    CLOCK_REALTIME)
                                edge_mono_ns = time.clock_gettime_ns(
                                    CLOCK_MONOTONIC)

                    if stale_at_assert:
                        overrun_ns = before_mono_ns - deadline_ns
                        first_skipped_slot = global_slot
                        local_slot += 1
                        global_slot += 1
                        self._record_schedule_skip(
                            first_skipped_slot, 1, overrun_ns)
                        continue

                    if assert_error is not None:
                        with self._stats_lock:
                            self._high_errors += 1
                        low_confirmed = line.close(force_idle=True)
                        close_detail = line.last_close_error
                        line = None
                        with self._stats_lock:
                            self._gpio_claimed = False
                            self._gpio_state = (
                                self.idle_value if low_confirmed else None)
                        text = 'DO3 assert failed: %s' % assert_error
                        if close_detail:
                            text += '; emergency close: %s' % close_detail
                        self._set_fatal(text)
                        with self._state_cv:
                            self._edge_in_progress = False
                            self._line_low_confirmed = low_confirmed
                            self._state_cv.notify_all()
                        break

                    timestamp_uncertainty_ns = max(
                        0, edge_mono_ns - before_mono_ns)
                    with self._stats_lock:
                        self._gpio_state = self.active_value

                    fall_deadline_ns = edge_mono_ns + pulse_ns
                    sleeper.until(fall_deadline_ns)
                    release_ok = True
                    release_error = None
                    close_detail = ''
                    try:
                        line.set_value(self.idle_value)
                    except Exception as exc:
                        release_ok = False
                        release_error = exc
                        with self._stats_lock:
                            self._low_errors += 1
                        # Do not log, allocate an event, or touch ROS while the
                        # line may still be high. Retry idle and release first.
                        low_confirmed = line.close()
                        close_detail = line.last_close_error
                        line = None
                    else:
                        low_confirmed = True
                    release_mono_ns = time.clock_gettime_ns(CLOCK_MONOTONIC)
                    with self._stats_lock:
                        if not release_ok:
                            self._gpio_claimed = False
                        self._gpio_state = (
                            self.idle_value
                            if low_confirmed else None)
                    if release_error is not None:
                        text = 'DO3 release failed: %s' % release_error
                        if close_detail:
                            text += '; emergency close: %s' % close_detail
                        self._set_fatal(text)
                    with self._state_cv:
                        self._edge_in_progress = False
                        self._line_low_confirmed = low_confirmed
                        self._state_cv.notify_all()

                    sequence += 1
                    scheduled_rt_ns = (
                        edge_rt_ns - (edge_mono_ns - deadline_ns))
                    step_detected = False
                    with self._stats_lock:
                        if self._last_edge_mono_ns:
                            clock_delta_error = (
                                (edge_rt_ns - self._last_edge_rt_ns)
                                - (edge_mono_ns - self._last_edge_mono_ns))
                            sampling_bound_ns = (
                                timestamp_uncertainty_ns
                                + self._last_timestamp_uncertainty_ns)
                            step_detected = (
                                abs(clock_delta_error)
                                > (self.clock_step_threshold_ns
                                   + sampling_bound_ns))
                            if step_detected:
                                self._clock_steps += 1
                            expected_period_ns = (
                                deadline_ns - self._last_edge_deadline_ns)
                            self._period_window.append(
                                (edge_mono_ns - self._last_edge_mono_ns)
                                - expected_period_ns)
                        self._last_edge_mono_ns = edge_mono_ns
                        self._last_edge_rt_ns = edge_rt_ns
                        self._last_edge_deadline_ns = deadline_ns
                        self._last_timestamp_uncertainty_ns = (
                            timestamp_uncertainty_ns)
                        self._successful_edges = sequence
                        self._lateness_window.append(
                            edge_mono_ns - deadline_ns)
                        self._set_duration_window.append(
                            timestamp_uncertainty_ns)
                        self._timestamp_uncertainty_window.append(
                            timestamp_uncertainty_ns)
                        self._pulse_width_window.append(
                            release_mono_ns - edge_mono_ns)
                        missed_total = self._missed_slots

                    event = TriggerEvent()
                    event.header.stamp = _time_msg(edge_rt_ns)
                    event.header.frame_id = self.source_id
                    event.session_id = self._session_id
                    event.sequence = sequence
                    event.schedule_slot = global_slot
                    event.scheduled_stamp = _time_msg(scheduled_rt_ns)
                    event.scheduled_monotonic_ns = deadline_ns
                    event.edge_monotonic_ns = edge_mono_ns
                    event.schedule_error_ns = edge_mono_ns - deadline_ns
                    event.set_call_duration_ns = timestamp_uncertainty_ns
                    event.software_timestamp_uncertainty_ns = (
                        timestamp_uncertainty_ns)
                    event.pulse_width_us = self.pulse_width_us
                    event.observed_pulse_width_ns = (
                        release_mono_ns - edge_mono_ns)
                    event.gpio_chip = self.gpio_chip
                    event.gpio_line = self.gpio_line
                    event.active_value = self.active_value
                    event.idle_value = self.idle_value
                    event.missed_schedule_slots = missed_total
                    event.release_succeeded = release_ok
                    event.line_low_confirmed = low_confirmed
                    event.realtime_step_detected = step_detected
                    event_queued = self._enqueue_trigger_event(event)
                    if not release_ok or not event_queued:
                        break
                    local_slot += 1
                    global_slot += 1
        except Exception as exc:
            pending_fatal = 'DO3 trigger worker failed: %s' % exc
        finally:
            if line is not None:
                low_confirmed = line.close()
                close_detail = line.last_close_error
                line = None
                if not low_confirmed and not pending_fatal:
                    pending_fatal = 'DO3 close could not confirm idle'
                    if close_detail:
                        pending_fatal += ': %s' % close_detail
            with self._stats_lock:
                self._gpio_claimed = False
                self._gpio_state = (
                    self.idle_value
                    if gpio_was_claimed and low_confirmed else None)
            with self._state_cv:
                self._edge_in_progress = False
                self._line_low_confirmed = low_confirmed
                self._worker_exited = True
                self._state_cv.notify_all()
            if pending_fatal:
                self._set_fatal(pending_fatal)

    def _record_schedule_skip(self, first_slot, count, overrun_ns):
        count = int(count)
        overrun_ns = max(0, int(overrun_ns))
        if count <= 0:
            raise ValueError('schedule skip count must be positive')
        with self._stats_lock:
            self._missed_slots += count
            self._schedule_skip_events += 1
            self._last_schedule_skip_overrun_ns = overrun_ns
            self._max_schedule_skip_overrun_ns = max(
                self._max_schedule_skip_overrun_ns, overrun_ns)
            self._last_skipped_schedule_slot = int(first_slot) + count - 1

    def _drain_events(self, drain_all=False):
        drained = 0
        limit = None if drain_all else 64
        while limit is None or drained < limit:
            try:
                msg = self._event_queue.get_nowait()
            except queue.Empty:
                break
            if not self.context.ok():
                with self._stats_lock:
                    self._unpublished_events += 1
                continue
            try:
                self.pub_event.publish(msg)
            except Exception as exc:
                with self._stats_lock:
                    self._event_publish_errors += 1
                    self._unpublished_events += 1
                self._set_fatal('trigger event publish failed: %s' % exc)
                break
            drained += 1

        if (not drain_all and not self._event_queue.empty()
                and self.context.ok()):
            try:
                self._event_guard.trigger()
            except Exception as exc:
                with self._stats_lock:
                    self._event_publish_errors += 1
                self._set_fatal('trigger event retrigger failed: %s' % exc)

    def _enqueue_trigger_event(self, event):
        """Queue one already-released edge or fail the trigger worker."""
        try:
            self._event_queue.put_nowait(event)
            self._event_guard.trigger()
        except queue.Full:
            with self._stats_lock:
                self._queue_overflows += 1
            self._set_fatal('trigger event queue overflow')
            return False
        except Exception as exc:
            self._set_fatal('trigger event guard failed: %s' % exc)
            return False
        return True

    def _discard_queued_events(self):
        discarded = 0
        while True:
            try:
                self._event_queue.get_nowait()
            except queue.Empty:
                break
            discarded += 1
        if discarded:
            with self._stats_lock:
                self._unpublished_events += discarded

    @staticmethod
    def _mean(values):
        return (sum(values) / len(values)) if values else 0.0

    @staticmethod
    def _p95(values):
        if not values:
            return 0.0
        ordered = sorted(values)
        return float(
            ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))])

    def _publish_diag(self):
        with self._stats_lock:
            claimed = self._gpio_claimed
            gpio_state = self._gpio_state
            edges = self._successful_edges
            missed = self._missed_slots
            skip_events = self._schedule_skip_events
            skip_overrun_last = self._last_schedule_skip_overrun_ns
            skip_overrun_max = self._max_schedule_skip_overrun_ns
            last_skipped_slot = self._last_skipped_schedule_slot
            high_errors = self._high_errors
            low_errors = self._low_errors
            overflows = self._queue_overflows
            publish_errors = self._event_publish_errors
            unpublished = self._unpublished_events
            clock_steps = self._clock_steps
            affinity_applied = self._affinity_applied
            arm_count = self._arm_count
            arm_overrun_last = self._last_arm_start_overrun_ns
            arm_overrun_max = self._max_arm_start_overrun_ns
            lateness = list(self._lateness_window)
            set_duration = list(self._set_duration_window)
            timestamp_uncertainty = list(
                self._timestamp_uncertainty_window)
            pulse_width = list(self._pulse_width_window)
            period_error = list(self._period_window)
        runtime_fault_count = self._runtime_fault_count
        last_runtime_fault = self._last_runtime_fault
        with self._state_cv:
            fatal = self._fatal_error
            camera_ready = self._camera_ready
            enabled = self._enabled
            edge_in_progress = self._edge_in_progress
            low_confirmed = self._line_low_confirmed
            worker_exited = self._worker_exited
            trigger_inhibit_latched = self._trigger_inhibit_latched
            trigger_inhibit_reason = self._trigger_inhibit_reason
        effective_ready = camera_ready or not self.require_camera_ready
        gpio_state_text = (
            str(gpio_state) if gpio_state is not None else 'unknown')

        if (fatal or high_errors or low_errors or overflows
                or publish_errors or not low_confirmed):
            level = DiagnosticStatus.ERROR
        elif (missed or clock_steps or runtime_fault_count
              or not claimed or not enabled
              or not effective_ready):
            level = DiagnosticStatus.WARN
        else:
            level = DiagnosticStatus.OK
        state = ('fatal=%s' % fatal if fatal else
                 'running' if claimed and enabled and effective_ready
                 else 'idle/not-ready')
        line = (
            '[trigger diag] %s edges=%d missed=%d gpio=%s '
            'late_mean/p95/max=%.0f/%.0f/%.0fns queue_drop=%d clock_step=%d'
            % (state, edges, missed, gpio_state_text,
               self._mean(lateness), self._p95(lateness),
               max(lateness) if lateness else 0, overflows, clock_steps))
        self.get_logger().info(line)

        arr = DiagnosticArray()
        arr.header.stamp = _time_msg(time.clock_gettime_ns(CLOCK_REALTIME))
        status = DiagnosticStatus(
            level=level,
            name='ct020_gpio_trigger',
            message=line,
            hardware_id='%s:%d' % (self.gpio_chip, self.gpio_line),
        )
        values = {
            'session_id': self._session_id,
            'frequency_hz': '%.0f' % self.frequency_hz,
            'pulse_width_us': str(self.pulse_width_us),
            'max_lateness_us': str(self.max_lateness_us),
            'enabled': str(enabled).lower(),
            'camera_ready': str(camera_ready).lower(),
            'effective_camera_ready': str(effective_ready).lower(),
            'trigger_inhibit_latched': str(
                trigger_inhibit_latched).lower(),
            'trigger_inhibit_reason': trigger_inhibit_reason,
            'gpio_claimed': str(claimed).lower(),
            'gpio_state': gpio_state_text,
            'gpio_low_confirmed': str(low_confirmed).lower(),
            'edge_in_progress': str(edge_in_progress).lower(),
            'worker_exited': str(worker_exited).lower(),
            'successful_edges': str(edges),
            'missed_schedule_slots': str(missed),
            'schedule_skip_events': str(skip_events),
            'schedule_skip_overrun_last_ns': str(skip_overrun_last),
            'schedule_skip_overrun_max_ns': str(skip_overrun_max),
            'last_skipped_schedule_slot': str(last_skipped_slot),
            'high_set_errors': str(high_errors),
            'low_set_errors': str(low_errors),
            'event_queue_overflows': str(overflows),
            'event_publish_errors': str(publish_errors),
            'unpublished_events': str(unpublished),
            'realtime_clock_steps': str(clock_steps),
            'cpu_affinity_requested': str(self.cpu_affinity),
            'cpu_affinity_applied': str(affinity_applied),
            'arm_count': str(arm_count),
            'arm_start_overrun_last_ns': str(arm_overrun_last),
            'arm_start_overrun_max_ns': str(arm_overrun_max),
            'lateness_mean_ns': '%.0f' % self._mean(lateness),
            'lateness_p95_ns': '%.0f' % self._p95(lateness),
            'lateness_max_ns': '%.0f' % (
                max(lateness) if lateness else 0),
            'set_call_mean_ns': '%.0f' % self._mean(set_duration),
            'timestamp_uncertainty_mean_ns': '%.0f' % self._mean(
                timestamp_uncertainty),
            'timestamp_uncertainty_max_ns': '%.0f' % (
                max(timestamp_uncertainty)
                if timestamp_uncertainty else 0),
            'pulse_observed_mean_ns': '%.0f' % self._mean(pulse_width),
            'period_error_mean_ns': '%.0f' % self._mean(period_error),
            'fatal_error': fatal,
            'runtime_fault_policy': (
                'annotate_retry_continue'
                if self.continue_on_runtime_faults else 'fail_closed'),
            'runtime_fault_count': str(runtime_fault_count),
            'last_runtime_fault': last_runtime_fault,
            'recovery_retry_s': str(self.recovery_retry_s),
        }
        status.values = [
            KeyValue(key=key, value=value) for key, value in values.items()]
        arr.status.append(status)
        self.pub_diag.publish(arr)

    def destroy_node(self):
        with self._state_cv:
            if self._destroy_started:
                return
            self._destroy_started = True
            self._enabled = False
            self._stop.set()
            self._state_cv.notify_all()
        # The rising-edge sleep checks stop at most every 50 ms. Never destroy
        # the publisher or guard while the GPIO owner can still use them.
        self._thread.join()
        if self.context.ok():
            self._drain_events(drain_all=True)
        if not self._event_queue.empty():
            self._discard_queued_events()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GpioTriggerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
