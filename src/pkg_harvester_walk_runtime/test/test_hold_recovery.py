from types import SimpleNamespace as NS
from pkg_harvester_walk_runtime import ros_runtime
from pkg_harvester_walk_runtime.core import DriveGate


def test_hold_requires_new_local_observations_executable_path_and_real_standstill(monkeypatch):
    now=[10.]
    monkeypatch.setattr(ros_runtime.time,'monotonic',lambda:now[0])
    clock=NS(now=lambda:NS(nanoseconds=round(now[0]*1e9)))
    n=NS(get_clock=lambda:clock,gate=DriveGate(),core=NS(controller=NS(v=0,w=0),plan_lease_s=.6,
         control_step=lambda *a:dict(v_left=.25,v_right=.25)),source_pose_timeout=1.,source_map_timeout=2.5,
         whole_field=True,map_grace_until_ns=0,epoch=0.,hold_wall_ns=0,plan_timeout=2.,plan_fault=10.,
         c8=dict(feedback_fresh='true',command_fresh='true',armed='true',c8_auto_feedback='true',drive_rpm_unsigned='80'))
    n.require_recording=False  # This fixture exercises input recovery without an attached recorder.
    n.gate.state='RUNNING'
    n.call_enable=lambda _: (_ for _ in ()).throw(AssertionError('unexpected enable'))
    def tick(t, local, path=True, rpm='80', valid=True,corridor=None):
        now[0]=t
        stamp=round(t*1e9)
        n.c8_time=t;n.c8['drive_rpm_unsigned']=rpm
        n.pose=dict(stamp=stamp,valid=valid,pose=(0.,0.,0.),v=0.,w=0.)
        n.map_stamp=stamp
        n.result=dict(started=t-.02,ready=True,local_stamp=round(local*1e9),
                      corridor_stamp=round((local if corridor is None else corridor)*1e9),
                      plan=dict(stop=not path,path=[dict(xy=[[0.,0.],[1.,0.]])] if path else []))
        ros_runtime.WalkingRuntime.execute(n)
        return n.gate.state,n.output
    assert tick(10.,9.9,valid=False)==('HOLD',(0.,0.))
    for t in (10.1,11.2):assert tick(t,9.9,rpm='0')==('HOLD',(0.,0.))
    assert tick(11.25,11.25,rpm='0',corridor=9.9)==('HOLD',(0.,0.))
    for t in (11.3,12.4):assert tick(t,t,path=False,rpm='0')==('HOLD',(0.,0.))
    for t in (12.5,13.7):assert tick(t,t)==('HOLD',(0.,0.))
    assert tick(13.8,13.8,rpm='0')==('HOLD',(0.,0.))
    assert tick(14.9,14.9,rpm='0')==('RUNNING',(0.,0.))
    assert tick(15.,15.,rpm='0')==('RUNNING',(.25,.25))


def test_late_plan_holds_and_only_a_missing_plan_latches(monkeypatch):
    # plan age counts from the inputs of the plan in hand: past plan_timeout the gate holds at zero (a slow tick is not
    # a fault), a fresh executable plan after standstill resumes; no plan for plan_fault latches planner_timeout
    now=[10.]
    monkeypatch.setattr(ros_runtime.time,'monotonic',lambda:now[0])
    clock=NS(now=lambda:NS(nanoseconds=round(now[0]*1e9)))
    n=NS(get_clock=lambda:clock,gate=DriveGate(),core=NS(controller=NS(v=0,w=0),plan_lease_s=.6,
         control_step=lambda *a:dict(v_left=.25,v_right=.25)),source_pose_timeout=1.,source_map_timeout=2.5,
         whole_field=True,map_grace_until_ns=0,epoch=0.,hold_wall_ns=0,plan_timeout=2.,plan_fault=10.,
         c8=dict(feedback_fresh='true',command_fresh='true',armed='true',c8_auto_feedback='true',drive_rpm_unsigned='0'))
    n.require_recording=False
    n.gate.state='RUNNING'
    disabled=[]
    n.call_enable=lambda enabled: disabled.append(enabled)
    def tick(t, started):
        now[0]=t
        stamp=round(t*1e9)
        n.c8_time=t
        n.pose=dict(stamp=stamp,valid=True,pose=(0.,0.,0.),v=0.,w=0.)
        n.map_stamp=stamp
        n.result=dict(started=started,ready=True,local_stamp=stamp,corridor_stamp=stamp,
                      plan=dict(stop=False,path=[dict(xy=[[0.,0.],[1.,0.]])]))
        ros_runtime.WalkingRuntime.execute(n)
        return n.gate.state,n.gate.reason,n.output
    assert tick(10.,9.9)[0]=='RUNNING'
    assert tick(12.2,10.)==('HOLD','waiting_for_late_plan',(0.,0.))       # 2.2 s: two slow ticks in a row
    assert tick(12.3,12.25)[0]=='HOLD'                                      # fresh plan: standstill first
    assert tick(13.4,13.35)[:2]==('RUNNING','inputs_recovered_after_stationary_hold') and not disabled
    assert tick(14.,13.95)[2]==(.25,.25)
    assert tick(16.2,14.)[:2]==('HOLD','waiting_for_late_plan')
    assert tick(24.1,14.)==('FAULT','planner_timeout',(0.,0.)) and disabled==[False]
