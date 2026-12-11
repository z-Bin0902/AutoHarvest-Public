import threading
from types import SimpleNamespace
import queue
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

import hikrobot_ct020_trigger.gpio_trigger_node as trigger_module  # noqa: E402


class _FakeSleeper:

    def __init__(self, result=True):
        self.result = result
        self.deadlines = []

    def until(self, deadline_ns, stop_event=None):
        self.deadlines.append((deadline_ns, stop_event))
        return self.result


def _node_for_arm_test(armed=True):
    node = object.__new__(trigger_module.GpioTriggerNode)
    node.start_delay_s = 0.25
    node._stop = threading.Event()
    node._armed = lambda: armed
    node._stats_lock = threading.Lock()
    node._arm_count = 0
    node._last_arm_start_overrun_ns = 0
    node._max_arm_start_overrun_ns = 0
    return node


def test_start_delay_overrun_precedes_periodic_epoch(monkeypatch):
    node = _node_for_arm_test()
    sleeper = _FakeSleeper()
    readings = iter([1_000_000_000, 1_500_000_000, 1_500_100_000])
    monkeypatch.setattr(
        trigger_module.time, 'clock_gettime_ns', lambda unused: next(readings))

    epoch_ns = node._arm_epoch_after_delay(sleeper)

    assert sleeper.deadlines == [(1_250_000_000, node._stop)]
    assert epoch_ns == 1_500_100_000
    assert node._arm_count == 1
    assert node._last_arm_start_overrun_ns == 250_000_000
    assert node._max_arm_start_overrun_ns == 250_000_000


def test_disarmed_during_start_delay_does_not_start_epoch(monkeypatch):
    node = _node_for_arm_test(armed=False)
    sleeper = _FakeSleeper()
    monkeypatch.setattr(
        trigger_module.time, 'clock_gettime_ns', lambda unused: 1_000_000_000)

    assert node._arm_epoch_after_delay(sleeper) is None
    assert node._arm_count == 0
    assert node._last_arm_start_overrun_ns == 0


class _Logger:

    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(('info', message))

    def warning(self, message):
        self.messages.append(('warning', message))

    def error(self, message):
        self.messages.append(('error', message))


def _node_for_inhibit_test():
    node = object.__new__(trigger_module.GpioTriggerNode)
    node.require_camera_ready = True
    node._state_cv = threading.Condition()
    node._camera_ready = False
    node._camera_ready_was_true = False
    node._enabled = True
    node._trigger_inhibit_latched = False
    node._trigger_inhibit_reason = ''
    node._fatal_error = ''
    node._stop = threading.Event()
    node._worker_exited = False
    node._edge_in_progress = False
    node._line_low_confirmed = True
    node.supervisor_stop_file = ''
    node.guard_fault_file = ''
    logger = _Logger()
    node.get_logger = lambda: logger
    return node, logger


def test_ready_drop_latches_trigger_disabled_for_session():
    node, unused_logger = _node_for_inhibit_test()

    node._on_camera_ready(SimpleNamespace(data=False))
    assert node._trigger_inhibit_latched is False

    node._on_camera_ready(SimpleNamespace(data=True))
    assert node._armed() is True
    node._on_camera_ready(SimpleNamespace(data=False))
    assert node._trigger_inhibit_latched is True
    assert node._enabled is False
    assert node._armed() is False

    node._on_camera_ready(SimpleNamespace(data=True))
    assert node._armed() is False


def test_enable_service_rejects_rearm_after_ready_drop():
    node, unused_logger = _node_for_inhibit_test()
    node._on_camera_ready(SimpleNamespace(data=True))
    node._on_camera_ready(SimpleNamespace(data=False))

    response = node._on_enable(
        SimpleNamespace(data=True),
        SimpleNamespace(success=None, message=''))

    assert response.success is False
    assert 'cannot enable trigger in this session' in response.message


def test_continuation_policy_pauses_and_resumes_with_camera_ready():
    node, logger = _node_for_inhibit_test()
    node.continue_on_runtime_faults = True

    node._on_camera_ready(SimpleNamespace(data=True))
    assert node._armed() is True
    node._on_camera_ready(SimpleNamespace(data=False))

    assert node._trigger_inhibit_latched is False
    assert node._enabled is True
    assert node._armed() is False
    assert any('paused until READY recovers' in message
               for level, message in logger.messages if level == 'warning')

    node._on_camera_ready(SimpleNamespace(data=True))
    assert node._armed() is True


def test_ready_drop_is_ignored_when_ready_gate_is_disabled():
    node, unused_logger = _node_for_inhibit_test()
    node.require_camera_ready = False
    node._camera_ready_was_true = True

    node._on_camera_ready(SimpleNamespace(data=False))

    assert node._trigger_inhibit_latched is False
    assert node._armed() is True


def test_nonempty_guard_fault_file_latches_before_next_edge(tmp_path):
    node, logger = _node_for_inhibit_test()
    fault_file = tmp_path / 'fault'
    fault_file.write_text('first fault\n')
    node.guard_fault_file = str(fault_file)

    assert node._poll_external_inhibit() is True
    assert node._trigger_inhibit_latched is True
    assert node._enabled is False
    assert node._poll_external_inhibit() is True
    assert len([item for item in logger.messages
                if item[0] == 'warning']) == 1


def test_continuation_policy_ignores_guard_fault_but_not_stop_file(tmp_path):
    node, unused_logger = _node_for_inhibit_test()
    node.continue_on_runtime_faults = True
    fault_file = tmp_path / 'fault'
    fault_file.write_text('annotated runtime fault\n')
    node.guard_fault_file = str(fault_file)

    assert node._poll_external_inhibit() is False
    assert node._trigger_inhibit_latched is False

    stop_file = tmp_path / 'stop'
    stop_file.touch()
    node.supervisor_stop_file = str(stop_file)
    assert node._poll_external_inhibit() is True


def test_supervisor_stop_file_latches_even_when_empty(tmp_path):
    node, unused_logger = _node_for_inhibit_test()
    stop_file = tmp_path / 'stop'
    stop_file.touch()
    node.supervisor_stop_file = str(stop_file)

    assert node._poll_external_inhibit() is True
    assert node._trigger_inhibit_reason == (
        'capture supervisor stop file exists')


def test_trigger_event_queue_overflow_is_immediately_fatal():
    node = object.__new__(trigger_module.GpioTriggerNode)
    node._event_queue = queue.Queue(maxsize=1)
    node._event_queue.put_nowait(object())
    node._event_guard = SimpleNamespace(
        trigger=lambda: (_ for _ in ()).throw(
            AssertionError('guard must not run for a full queue')))
    node._stats_lock = threading.Lock()
    node._queue_overflows = 0
    fatal_errors = []
    node._set_fatal = fatal_errors.append

    assert node._enqueue_trigger_event(object()) is False
    assert node._queue_overflows == 1
    assert fatal_errors == ['trigger event queue overflow']


def test_runtime_gpio_fault_requests_retry_without_stopping_node():
    node, logger = _node_for_inhibit_test()
    node.continue_on_runtime_faults = True
    node._runtime_fault_count = 0
    node._last_runtime_fault = ''
    node._recover_requested = False
    node._resume_after_fault = False

    node._set_fatal('DO3 assert failed')

    assert node._stop.is_set() is False
    assert node._enabled is False
    assert node._recover_requested is True
    assert node._resume_after_fault is True
    assert node._runtime_fault_count == 1
    assert node._last_runtime_fault == 'DO3 assert failed'
    assert any('capture continues' in message
               for level, message in logger.messages if level == 'error')


def test_explicit_disable_cancels_pending_runtime_auto_resume():
    node, unused_logger = _node_for_inhibit_test()
    node.continue_on_runtime_faults = True
    node._fatal_error = ''
    node._worker_exited = False
    node._resume_after_fault = True
    response = SimpleNamespace(success=False, message='')

    node._on_enable(SimpleNamespace(data=False), response)

    assert response.success is True
    assert node._enabled is False
    assert node._resume_after_fault is False


def test_disable_during_retry_delay_prevents_gpio_auto_resume():
    node, unused_logger = _node_for_inhibit_test()
    node.continue_on_runtime_faults = True
    node.recovery_retry_s = 1.0
    node._recover_requested = False
    node._resume_after_fault = False
    node._fatal_error = ''
    observed_retry_enabled = []
    attempts = 0

    class _StopWithDisable:
        def is_set(self):
            return False

        def wait(self, unused_timeout):
            response = SimpleNamespace(success=False, message='')
            node._on_enable(SimpleNamespace(data=False), response)
            assert response.success is True
            return False

    node._stop = _StopWithDisable()

    def worker_once():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            with node._state_cv:
                node._fatal_error = 'test fault'
                node._recover_requested = True
                node._resume_after_fault = True
                node._enabled = False
            return
        observed_retry_enabled.append(node._enabled)

    node._gpio_worker_once = worker_once

    node._gpio_worker()

    assert attempts == 2
    assert observed_retry_enabled == [False]


def test_gpio_retry_continues_trigger_sequence_and_schedule_slot():
    node = object.__new__(trigger_module.GpioTriggerNode)
    node._stats_lock = threading.Lock()
    node._successful_edges = 41
    node._missed_slots = 3
    node._last_skipped_schedule_slot = 43

    sequence, global_slot = node._next_trigger_identities()

    assert sequence == 41
    assert global_slot == 45


def test_schedule_skip_records_exact_slot_and_overrun_evidence():
    node = object.__new__(trigger_module.GpioTriggerNode)
    node._stats_lock = threading.Lock()
    node._missed_slots = 0
    node._schedule_skip_events = 0
    node._last_schedule_skip_overrun_ns = 0
    node._max_schedule_skip_overrun_ns = 0
    node._last_skipped_schedule_slot = 0

    node._record_schedule_skip(2188, 1, 10_250_000)
    node._record_schedule_skip(3000, 2, 25_000_000)

    assert node._missed_slots == 3
    assert node._schedule_skip_events == 2
    assert node._last_schedule_skip_overrun_ns == 25_000_000
    assert node._max_schedule_skip_overrun_ns == 25_000_000
    assert node._last_skipped_schedule_slot == 3001
