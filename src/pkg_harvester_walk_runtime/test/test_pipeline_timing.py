"""Timing instrumentation must include IPC/pre/post work without changing planning gates."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from autohar_planning_core import load_config
from pkg_harvester_walk_runtime.planning_process import PlanningProcess
from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime


def test_planning_process_timing_and_checkpoint(tmp_path):
    src=Path(__file__).resolve().parents[2]
    cfg=load_config(src/'autohar_planning_core/config/planning.json')
    vehicle=json.loads((src/'pkg_harvester_description/config/tracked_measured.json').read_text())
    p=PlanningProcess(cfg,vehicle,'first_corner')
    try:
        request=time.monotonic_ns()
        p.send('tick',1.,[],None,0.,False,False,False,True,None,request)
        reply=p.receive(10);received=time.monotonic_ns()
        assert reply and reply[0]=='plan'
        timing=reply[3]['timing']
        assert timing['requested_mono_ns']==request
        stages=sum(timing[k] for k in ['input_queue_ms','pre_plan_ms','plan_step_ms','post_plan_ms'])
        delivery=(received-timing['response_ready_mono_ns'])/1e6
        assert stages+delivery==pytest.approx((received-request)/1e6,abs=1e-6)
        assert all(timing[k]>=0 for k in ['apply_delta_ms','harvest_snapshot_ms'])
        assert timing['last_checkpoint_ms'] is None
        path=tmp_path/'job.npz'
        p.send('save',str(path),'test')
        p.send('tick',2.,[],None,0.,False,False,False,False,None,time.monotonic_ns())
        reply=p.receive(10)
        assert reply[0]=='plan' and path.is_file()
        assert reply[3]['timing']['last_checkpoint_ms']>=0
        # Existing callers can still send the original tuple.
        p.send('tick',3.,[],None,0.,False,False,False,False,None)
        reply=p.receive(10)
        assert reply[0]=='plan' and reply[3]['timing']['input_queue_ms'] is None
    finally:p.close()


def test_runtime_records_complete_round_trip_without_changing_lease_start():
    class Done:
        def __init__(self):self.calls=0
        def wait(self,seconds):
            self.calls+=1
            return self.calls>1
        def is_set(self):return False
    sent=[]
    info=dict(local_observed_s=None,corridor_observed_s=None,local_map_ready=False,state='WAIT',
              history_ready=False,grid_shifts=0,reason='no_pose',field={},plan_ms=0.)
    def receive(timeout):
        request=next(m for m in sent if m[0]=='tick')[-1]
        result=dict(info,timing=dict(requested_mono_ns=request,response_ready_mono_ns=time.monotonic_ns()))
        return ('plan',1,dict(stop=True,path=[]),result,None)
    n=NS(done=Done(),planning=NS(alive=lambda:True,send=lambda *m:sent.append(m),receive=receive),
         lock=threading.Lock(),epoch=0.,pose=None,pending=[],map_stamp=0,reference_sent=None,
         restore_pending=False,resume_requested=False,result=None,source_pose_timeout=1.,
         source_map_timeout=2.5,map_grace_until_ns=0,frame='',gate=NS(state='IDLE'),
         get_clock=lambda:NS(now=lambda:NS(nanoseconds=1_000_000_000)),
         diagnostics=NS(plan=lambda _:None),state_file='',error=None,
         capture_exception=lambda _:None)
    WalkingRuntime.work(n)
    assert n.error is None and n.result['plan']['stop']
    timing=n.result['timing']
    assert timing['round_trip_ms']>=timing['response_delivery_ms']>=0
    assert n.result['started']<=timing['requested_mono_ns']/1e9<=n.result['finished']
    assert next(m for m in sent if m[0]=='tick')[8] is False
