import threading
import time
from types import SimpleNamespace
import numpy as np
import pytest
from dual_fusion import settings, fuse_same_frame, softmax, RefinementBuffer, semantic_model_id


def test_class_remap_letterbox_and_background_fallback():
    p=settings({})
    fast=np.zeros((512,512,4),np.float32);fast[:,:,0]=8
    for source,target in [(1,1),(2,3),(3,0),(4,2)]:
        slow=np.full((512,512,5),-8,np.float32);slow[:,:,source]=8
        fused,stats=fuse_same_frame(fast,slow,(1240,1624),p)
        assert np.all(fused[62:450,:,].argmax(2)==target)
        assert np.isfinite(fused).all() and stats['eligible_fraction'] == 1
    slow[:]=-8;slow[:,:,0]=8
    fused,stats=fuse_same_frame(fast,slow,(1240,1624),p)
    assert np.allclose(softmax(fused),softmax(fast),atol=1e-6)
    assert stats['changed_fraction']==0


def test_uncertain_and_obstacle_guard_and_nonfinite():
    fast=np.zeros((512,512,4),np.float32);fast[:,:,3]=8
    slow=np.zeros((512,512,5),np.float32);slow[:,:,1]=8
    fused,_=fuse_same_frame(fast,slow,(1240,1624),settings({}))
    assert np.all(fused.argmax(2)==3)
    fast[0,0,0]=np.nan
    with pytest.raises(ValueError):fuse_same_frame(fast,slow,(1240,1624),settings({}))


def test_refinements_never_rewind_or_use_expired_source():
    q=RefinementBuffer(.75)
    q.add(10,'already',0,10)
    q.add(200_000_000,'old_source',0,10)
    q.add(900_000_000,'fresh',900_000_000,10)
    assert q.choose({200_000_000,900_000_000},10,1_000_000_000,1_000_000_000)==(900_000_000,('fresh',900_000_000))
    assert not q.items
    q.add(1_100_000_000,'not_ready',1_100_000_000,900_000_000)
    assert q.choose(set(),900_000_000,1_100_000_000,1_100_000_000) is None
    assert q.choose({1_100_000_000},900_000_000,1_100_000_000,2_000_000_000) is None


def test_model_binding_and_rate_validation():
    cfg={'model_id':'fast'}
    assert semantic_model_id(cfg)=='fast'
    assert semantic_model_id(dict(cfg,dual_model={'enabled':True}))!='fast'
    with pytest.raises(ValueError):settings({'dual_model':{'rate_hz':0}})


def test_worker_latest_only_rate_limit_and_failure_fallback():
    from unet_refinement import RefinementWorker
    calls=[];failed=[];first=threading.Event();second=threading.Event()
    class Predictor:
        def forward(self,rgb):
            calls.append(time.monotonic())
            return np.zeros((512,512,5),np.float32)
    outputs=[]
    def publish(header,stamp,scores,details):
        outputs.append(stamp)
        (first if len(outputs)==1 else second).set()
    p=settings({'dual_model':{'rate_hz':5.}})
    w=RefinementWorker(Predictor(),p,publish,failed.append)
    item=lambda i:(None,i,np.zeros((16,16,3),np.uint8),np.zeros((512,512,4),np.float32),time.monotonic_ns())
    try:
        w.offer(item(1));assert first.wait(2)
        for i in range(2,20):w.offer(item(i))
        assert second.wait(2)
        assert outputs[:2]==[1,19]
        assert calls[1]-calls[0]>=.19
        assert w.replaced>=17 and not failed
    finally:w.close()
    class Broken:
        def forward(self,rgb):raise RuntimeError('injected failure')
    w=RefinementWorker(Broken(),p,publish,failed.append)
    w.offer(item(20));w.thread.join(2)
    w.offer(item(21));w.close()
    assert len(failed)==1 and 'injected failure' in failed[0]


def test_map_prefers_ready_refinement_without_waiting_for_missing_one():
    from native_node import LiveMap
    from collections import deque
    from sensor_msgs.msg import Image
    def message(t):
        m=Image();m.header.stamp.sec=1;m.header.stamp.nanosec=t
        return m
    first,second,slow=message(0),message(200_000_000),message(0)
    t=1_000_000_000
    n=SimpleNamespace(nav_lock=threading.Lock(),cache_lock=threading.Lock(),
        nav=SimpleNamespace(poses=[(t+400_000_000,)]),
        clouds={t:None,t+200_000_000:None},
        camera=SimpleNamespace(max_delta=60_000_000,lock=threading.Lock(),images=[(t,),(t+200_000_000,),(t+300_000_000,)]),
        pending=deque([(first,0),(second,0)]),replaced=0,
        ready_since={},refinements=RefinementBuffer(.75),selected_stamp=-1,selected_branch='segformer')
    n.refinements.add(t,slow,time.monotonic_ns(),-1)
    assert LiveMap.choose_ready(n)[0] is slow
    assert n.selected_stamp==t and n.selected_branch=='segformer_unet'
    assert LiveMap.choose_ready(n)[0] is second
    assert n.selected_branch=='segformer'
    n.refinements.add(t,slow,time.monotonic_ns(),n.selected_stamp)
    assert not n.refinements.items
