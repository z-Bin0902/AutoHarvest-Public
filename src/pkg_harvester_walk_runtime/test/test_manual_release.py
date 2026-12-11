"""End-of-mission manual handover, with fake transport and no vehicle."""
from types import SimpleNamespace
import pytest
from rclpy.task import Future
from std_srvs.srv import Trigger, SetBool
from pkg_harvester_walk_runtime import ros_runtime as runtime
from pkg_harvester_walk_runtime.core import DriveGate


class Client:
    def __init__(self):
        self.calls = []
        self.ready = True

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        future = Future()
        self.calls.append((request, future))
        return future


class Harness:
    stop = runtime.WalkingRuntime.stop
    start = runtime.WalkingRuntime.start
    guard = runtime.WalkingRuntime.guard
    execute = runtime.WalkingRuntime.execute
    finish_automatic = runtime.WalkingRuntime.finish_automatic
    process_manual_release = runtime.WalkingRuntime.process_manual_release
    call_enable = runtime.WalkingRuntime.call_enable

    def __init__(self, clock):
        self.require_recording = False
        self.clock = clock
        self.gate = DriveGate()
        self.gate.state = 'RUNNING'
        self.manual = self.estop = self.paused = False
        self.error = ''
        self.request = None
        self.manual_release = dict(state='not_requested', reason='')
        self.release_stopped_since = None
        self.enable, self.release, self.reset_can = Client(), Client(), Client()
        self.c8_time = clock[0]
        self.c8 = dict(feedback_fresh='true', command_fresh='true', armed='true',
                       drive_rpm_unsigned='0', c8_auto_feedback='true', mode_byte_sent='7',
                       c8_remote_selected='true', c8_stop_latched='false')
        self.auto_start = True
        self.logs = []

    def get_logger(self):
        return SimpleNamespace(error=self.logs.append, info=self.logs.append)

    def capture_exception(self, source):
        self.logs.append(source)

    def recording_ready(self):
        return True

    def count_publishers(self, _):
        return 1

    def advance(self, seconds):
        self.clock[0] += seconds
        self.c8_time = self.clock[0]

    def disable_done(self):
        self.enable.calls[-1][1].set_result(SetBool.Response(success=True))
        self.c8['armed'] = 'false'

    def request_release(self):
        self.stop(None, Trigger.Response())
        self.disable_done()
        self.process_manual_release()
        self.advance(.61)
        self.process_manual_release()
        assert len(self.release.calls) == 1


@pytest.fixture
def node(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(runtime, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    return Harness(clock)


def test_control_timer_preempts_tracking_on_bus_off_without_a_planner_tick(node):
    node.auto_start = False
    commands = []
    node.publish_tracks = lambda: commands.append(node.output)
    node.publish_status = lambda: None
    node.execute = lambda: setattr(node, 'output', (.2, .3))

    runtime.WalkingRuntime.tick(node)
    node.c8['can_fault'] = 'CAN_bus_off'
    node.advance(.05)
    runtime.WalkingRuntime.tick(node)
    node.advance(.05)
    runtime.WalkingRuntime.tick(node)

    assert commands == [(.2, .3), (0., 0.), (0., 0.)]
    assert node.gate.state == 'FAULT' and node.gate.reason == 'CAN_bus_off'
    assert [request.data for request, _ in node.enable.calls] == [False]


def test_stop_pulse_before_next_tick_latches_and_publishes_zero(node):
    writes = []
    node.publish_tracks = lambda: writes.append(node.output)
    receive = runtime.WalkingRuntime.receive_estop
    receive(node, SimpleNamespace(data=True))
    receive(node, SimpleNamespace(data=False))
    assert writes == [(0., 0.)]
    assert node.gate.state == 'FAULT' and node.gate.reason == 'estop'
    assert not node.estop and not node.auto_start
    assert [r.data for r, _ in node.enable.calls] == [False]


def test_estop_preserves_existing_can_fault_and_manual_ownership(node):
    receive = runtime.WalkingRuntime.receive_estop
    node.gate.halt('CAN_bus_off')
    receive(node, SimpleNamespace(data=True))
    assert node.gate.reason == 'CAN_bus_off'
    node.manual = True
    node.gate.halt('manual_override')
    receive(node, SimpleNamespace(data=True))
    assert node.gate.reason == 'manual_override' and not node.enable.calls


def test_stop_waits_for_disable_and_confirmed_standstill(node):
    reply = node.stop(None, Trigger.Response())
    assert reply.success and node.output == (0., 0.) and not node.auto_start
    node.process_manual_release()
    assert not node.release.calls
    node.disable_done()
    node.c8['drive_rpm_unsigned'] = '5'
    node.advance(1.)
    node.process_manual_release()
    assert not node.release.calls
    node.c8['drive_rpm_unsigned'] = '0'
    node.process_manual_release()
    node.advance(.61)
    node.process_manual_release()
    assert len(node.release.calls) == 1
    assert node.manual_release['state'] == 'requesting'


def test_release_waits_for_real_manual_flags_after_service_reply(node):
    node.request_release()
    node.release.calls[-1][1].set_result(Trigger.Response(success=True))
    node.c8.update(mode_byte_sent='0', c8_auto_feedback='false', c8_stop_latched='true')
    node.process_manual_release()
    assert node.manual_release['state'] == 'waiting_for_confirmation'
    node.c8.update(c8_stop_latched='false', c8_remote_selected='false')
    node.c8_time -= 1.
    node.process_manual_release()
    assert node.manual_release['state'] == 'waiting_for_confirmation'
    node.advance(.01)
    node.process_manual_release()
    assert node.manual_release['state'] == 'confirmed'
    assert not any(req.data for req, _ in node.enable.calls)


def test_missing_feedback_times_out_without_claiming_manual(node):
    node.stop(None, Trigger.Response())
    node.disable_done()
    node.c8['feedback_fresh'] = 'false'
    node.advance(1.)
    node.process_manual_release()
    assert not node.release.calls
    node.advance(10.)
    node.process_manual_release()
    assert node.manual_release['state'] == 'failed'
    assert node.manual_release['reason'] == 'manual_release_timeout'


def test_release_rejection_does_not_retry_or_reenable(node):
    node.request_release()
    node.release.calls[-1][1].set_result(Trigger.Response(success=False, message='not_stopped'))
    node.advance(1.)
    node.process_manual_release()
    assert node.manual_release == dict(node.manual_release, state='failed', reason='not_stopped')
    assert len(node.release.calls) == 1
    assert not any(req.data for req, _ in node.enable.calls)


@pytest.mark.parametrize('cause', ['paused', 'estop', 'error'])
def test_fault_or_pause_stops_without_releasing_to_manual(node, cause):
    setattr(node, cause, 'planner_failed' if cause == 'error' else True)
    node.guard()
    node.process_manual_release()
    assert node.gate.state == 'FAULT'
    assert node.manual_release['state'] == 'not_requested'
    assert not node.release.calls


def test_new_start_is_rejected_during_handover(node):
    node.request_release()
    reply = node.start(None, Trigger.Response())
    assert not reply.success
    assert 'manual release still pending' in reply.message


@pytest.mark.parametrize('whole_field', [True, False])
def test_actual_completion_branches_request_manual_handover(node, monkeypatch, whole_field):
    monkeypatch.setattr(runtime, 'input_readiness', lambda *_: (True, True))
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100000000000))
    node.pose = dict(pose=[0., 0., 2.], v=0., w=0., stamp=100000000000)
    node.map_stamp = 100000000000
    node.source_pose_timeout = node.source_map_timeout = 1.
    node.map_grace_until_ns = 0
    node.plan_timeout, node.plan_fault, node.epoch = 2., 10., 0.
    node.core = SimpleNamespace(control_step=lambda *_: dict(v_left=0., v_right=0.))
    node.result = dict(ready=True, local_stamp=100000000000, started=100., plan={},
                       field=dict(complete=whole_field), state='EDGE_HARVEST')
    node.whole_field = whole_field
    node.seen_corner, node.stop_at_corner = True, True
    node.initial_yaw, node.edge_since = 0., 95.
    node.execute()
    assert node.completed and node.gate.state == 'COMPLETE'
    assert node.manual_release['state'] == 'waiting_for_stop'
    assert node.output == (0., 0.)
    assert node.enable.calls[-1][0].data is False


@pytest.mark.parametrize('state', ['IDLE','RUNNING','HOLD','ARMING','ACK','STOPPING','COMPLETE'])
def test_busoff_latches_gate_even_when_feedback_recovers(node, state):
    node.gate.state = state
    node.c8['can_fault'] = 'CAN_bus_off'
    node.guard()
    assert node.gate.state == 'FAULT' and not node.auto_start
    assert node.output == (0., 0.)
    node.disable_done()
    node.c8.update(can_fault='', armed='false', feedback_fresh='true')
    node.guard()
    assert node.gate.state == 'FAULT'
    assert not any(req.data for req, _ in node.enable.calls)


def test_operator_reset_never_starts_until_another_start_after_manual_confirmation(node):
    node.c8['can_fault'] = 'CAN_bus_off'
    node.guard()
    node.disable_done()
    reply = node.start(None, Trigger.Response())
    assert reply.success and 'reset requested only' in reply.message
    node.reset_can.calls[-1][1].set_result(Trigger.Response(success=True))
    assert node.gate.state == 'FAULT'
    assert not any(req.data for req, _ in node.enable.calls)
    assert not node.start(None, Trigger.Response()).success
    node.c8.update(can_fault='', mode_byte_sent='0', c8_auto_feedback='false',
                   c8_remote_selected='false', c8_stop_latched='false')
    node.process_manual_release()
    assert node.manual_release['state'] == 'confirmed'
    node.pose = None
    reply = node.start(None, Trigger.Response())
    assert reply.success and node.gate.state != 'FAULT'


def test_late_pre_fault_enable_reply_cannot_restart_after_busoff(node):
    node.gate.state = 'ARMING'
    node.call_enable(True)
    node.c8['can_fault'] = 'CAN_bus_off'
    node.guard()
    node.enable.calls[0][1].set_result(SetBool.Response(success=True))
    assert node.gate.state == 'FAULT'
    assert node.enable.calls[-1][0].data is False


def test_rejected_operator_reset_remains_stopped_and_reports_reason(node):
    node.c8['can_fault'] = 'CAN_bus_off'
    node.guard()
    node.disable_done()
    assert node.start(None, Trigger.Response()).success
    node.reset_can.calls[-1][1].set_result(Trigger.Response(success=False,message='feedback_stale'))
    assert node.manual_release == dict(state='failed',reason='feedback_stale')
    assert node.gate.state == 'FAULT' and not node.auto_start
    assert not any(req.data for req, _ in node.enable.calls)
