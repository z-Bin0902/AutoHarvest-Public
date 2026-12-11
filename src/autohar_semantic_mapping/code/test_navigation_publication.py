"""Pose publication sends quality for exactly the transmitted pose history."""
from collections import Counter, OrderedDict, deque
from types import SimpleNamespace
import json
import time
import numpy as np
from bindings import ROOT, read
from navigation_node import NavigationProvider
from pose_quality import SCHEMA, receive_quality, require_mapping_support


def test_quality_window_matches_poses_and_preserves_receiver_history():
    now_ns=12_000_000_000
    poses=deque((t,0,np.zeros(3),np.array([0.,0.,0.,1.]))
                for t in range(2_000_000_000,now_ns+1,20_000_000))
    qualities=OrderedDict((t,dict(schema=SCHEMA,stamp_ns=t,chain=c,map_eligible=True,reason='ready'))
                          for t,c,_,_ in poses)
    gaps=[dict(start_ns=3_000_000_000,end_ns=3_020_000_000)]
    captured=[]
    cfg=read(ROOT/'config/run.json')
    core=SimpleNamespace(last_event_ns=now_ns,poses=poses,counts={},
        cfg=cfg['navigation'],origin_ready=True,
        pose_quality=qualities,unsupported_intervals=gaps,stream_status=lambda:{'map_eligible':True})
    n=SimpleNamespace(core=core,cfg=cfg,last_publish_wall=0.,
        last_input_wall=time.monotonic(),received=Counter(imu=5000,gnss=50),
        context=SimpleNamespace(ok=lambda:True),publisher=SimpleNamespace(publish=captured.append),
        performance=Counter(),last_emitted=-1)
    NavigationProvider.publish_new(n,force=True)
    payload=json.loads(captured[0].data)
    sent_stamps={r[0] for r in payload['poses']}
    assert sent_stamps
    assert {q['stamp_ns'] for q in payload['pose_quality']} == sent_stamps
    assert len(payload['pose_quality']) == 51
    assert payload['unsupported_intervals']==gaps
    assert payload['received_counts']=={'imu':5000,'gnss':50}
    assert payload['geodetic_origin']==cfg['navigation']['geodetic_origin']
    assert n.last_emitted==now_ns

    receiver=SimpleNamespace(poses=poses,pose_quality={10_500_000_000:qualities[10_500_000_000]})
    receive_quality(receiver,payload)
    assert 10_500_000_000 in receiver.pose_quality
    assert receiver.unsupported_intervals==gaps
    support=require_mapping_support(list(poses),receiver.pose_quality,receiver.unsupported_intervals,
        11_500_000_000,11_600_000_000)
    assert support['accepted']


def test_receipt_counters_do_not_depend_on_initialized_pose_or_worker_progress():
    captured=[]
    n=SimpleNamespace(received=Counter(imu=200,gnss=3),
        receipt_publisher=SimpleNamespace(publish=captured.append),
        context=SimpleNamespace(ok=lambda:True))
    # No navigation core is needed: the callback receipt is independent of poses.
    NavigationProvider.publish_receipt(n)
    assert list(captured[-1].data)==[200,3]
    n.received['imu']+=1
    NavigationProvider.publish_receipt(n)
    assert list(captured[-1].data)==[201,3]
    n.context.ok=lambda:False
    NavigationProvider.publish_receipt(n)
    assert len(captured)==2
