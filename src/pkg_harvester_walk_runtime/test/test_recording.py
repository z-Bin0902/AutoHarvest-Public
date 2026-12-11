from types import SimpleNamespace
import time
from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime
from pkg_harvester_walk_runtime.core import DriveGate

def test_quiet_preview_only_admits_handshake_until_first_recorded_transmission():
    from types import SimpleNamespace
    n=SimpleNamespace(require_recording=True, simulated=True, recording={'state':'recording_idle_tx'},
                      recording_received=time.monotonic(),gate=DriveGate())
    assert WalkingRuntime.recording_ready(n)
    n.simulated=False
    assert not WalkingRuntime.recording_ready(n)
    n.simulated=True
    n.gate.state='ACK'; n.gate.deadline=2.
    assert n.gate.step(.4,0.,0.,0.,0.,True,True,True,True,True,recording_confirmed=False)==(0.,0.,None)
    assert n.gate.state=='ACK'
    n.gate.step(.6,0.,0.,0.,0.,True,True,True,True,True,recording_confirmed=True)
    assert n.gate.state=='RUNNING' and not WalkingRuntime.recording_ready(n)
    n.gate.state='ACK';n.gate.deadline=1.
    n.gate.step(1.1,0.,0.,0.,0.,True,True,True,True,True,recording_confirmed=False)
    assert n.gate.state=='FAULT'


def test_recording_required_for_start_and_loss_revokes_permission():
    n=SimpleNamespace(require_recording=True,recording={},recording_received=-1.,
        manual=False,estop=False,paused=False,request=None,gate=DriveGate(),error='',c8={},
        manual_release=dict(state='not_requested',reason=''))
    n.recording_ready=lambda:WalkingRuntime.recording_ready(n)
    reply=SimpleNamespace(success=None,message='')
    assert not WalkingRuntime.start(n,None,reply).success
    assert 'recording' in reply.message
    n.recording=dict(state='recording');n.recording_received=time.monotonic()
    assert n.recording_ready()
    n.recording_received-=3.
    n.gate.state='RUNNING';calls=[];n.call_enable=calls.append
    WalkingRuntime.guard(n)
    assert n.gate.state=='FAULT' and n.gate.reason=='automatic_recording_unavailable'
    assert calls==[False]
    n.recording_received=time.monotonic()
    assert n.gate.step(time.monotonic(),.5,.5,0,0,True,True,True,True)==(0.,0.,None)

def test_manual_override_never_auto_resumes_on_recorder_health():
    n=SimpleNamespace(require_recording=True,recording=dict(state='recording'),recording_received=time.monotonic(),
        manual=True,gate=DriveGate())
    reply=SimpleNamespace(success=None,message='')
    assert not WalkingRuntime.start(n,None,reply).success
    assert 'manual' in reply.message
