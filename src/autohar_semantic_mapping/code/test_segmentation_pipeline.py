"""CPU-only checks of production methods; no ROS node or CUDA context is created."""
import ast
from perception_native import logits_bytes, normalization_table, normalize_chw
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace as NS
import json
import threading
import time
import traceback

import numpy as np
import pytest
from PIL import Image as PILImage
from autohar_segformer.images import letterbox


def methods(filename, name, names, namespace):
    tree = ast.parse(Path(filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = []; cls.keywords = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(filename), 'exec'), namespace)
    return namespace[name]


def image_contract():
    from bindings import RESEARCH
    path = RESEARCH/'segformer_b0_single/train_image.py'
    if not path.exists():
        pytest.skip('frozen training preprocessing reference is unavailable')
    cfg = json.loads(path.with_name('plan.json').read_text())
    mean = np.array(cfg['image_mean'], np.float32)
    ns = dict(np=np, Image=NS(fromarray=PILImage.fromarray, Resampling=getattr(PILImage,'Resampling',PILImage)),
              letterbox=letterbox, SIZE=cfg['input_size'],
              MEAN=mean, STD=np.array(cfg['image_std'], np.float32),
              FILL=tuple(round(float(x)*255) for x in mean))
    pair = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'pair')
    exec(compile(ast.Module(body=[pair], type_ignores=[]), str(path), 'exec'), ns)
    return NS(**ns)


@pytest.mark.parametrize('shape', [(1240,1624), (512,512), (17,31), (31,17), (1,512), (512,1)])
def test_image_tensor_and_letterbox_exact(shape):
    original = image_contract()
    cls = methods(Path(__file__).with_name('trt_predictor.py'), 'TensorRTPredictor', ['preprocess'], dict(normalize_chw=normalize_chw))
    rng = np.random.default_rng(1117)
    rgb = rng.integers(0,256,(*shape,3),dtype=np.uint8)[:, ::-1]  # non-contiguous input
    before = rgb.copy()
    expected, _, geometry, _ = original.pair(rgb, np.zeros(shape,np.uint8), augment=False)
    actual, got_geometry = cls.preprocess(NS(original=original, normalization=normalization_table(original.MEAN, original.STD)), rgb)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype and actual.flags.c_contiguous and got_geometry == geometry
    np.testing.assert_array_equal(rgb, before)


def scheduler(preprocess_s=.005, broken=False):
    class Message:
        pass
    ns = dict(np=np, threading=threading, time=time, traceback=traceback, logits_bytes=logits_bytes, json=json,
              Image=Message, String=lambda **k:NS(**k), stamp=lambda m:m.header.stamp,
              deserialize_message=lambda raw,_:raw, decode_rgb=lambda m:m.rgb)
    cls = methods(Path(__file__).with_name('segmentation_v3.py'), 'AdaptedNode',
                  ['receive','prepare','work'], ns)
    n = cls()
    n.condition=threading.Condition();n.finish=threading.Event()
    n.pending=None;n.prepared=None;n.prepare_due=0.;n.prepare_lead_s=0.
    n.received=n.processed=n.replaced=n.preprocessed=n.replaced_prepared=0
    n.failure=None;n.refiner=None;n.refinement_failure=None;n.dual={'enabled':False}
    n.cfg=dict(start_ns=0,end_ns=10**12,max_segmentation_rate_hz=5.)
    n.rows=[];n.calls=[];n.published=[];n.context=NS(ok=lambda:True)
    n.log=NS(write=lambda _:None);n.status_pub=NS(publish=lambda _:None)
    n.get_logger=lambda:NS(fatal=lambda _:None)
    def prep(rgb):
        n.calls.append(int(rgb[0,0,0]))
        if broken:raise RuntimeError('injected preprocessing failure')
        time.sleep(preprocess_s)
        return rgb, None
    n.predictor=NS(preprocess=prep,forward=lambda x:np.zeros((2,2,4),np.float32))
    n.pub=NS(publish=lambda m:n.published.append((m.header.stamp,time.monotonic())))
    def offer(i):
        n.receive(NS(header=NS(stamp=i),rgb=np.full((8,8,3),i,np.uint8)))
    return n,offer


def stop(n, threads):
    n.finish.set()
    with n.condition:n.condition.notify_all()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()


def wait_for(predicate, timeout=2):
    end=time.monotonic()+timeout
    while not predicate() and time.monotonic()<end:time.sleep(.002)
    assert predicate()


def test_preparation_waits_for_consumption_and_takes_latest_raw():
    n,offer=scheduler()
    n.prepared=object()
    thread=threading.Thread(target=n.prepare);thread.start()
    try:
        for i in range(1,20):offer(i)
        time.sleep(.03)
        assert n.calls == []
        with n.condition:
            n.prepared=None;n.prepare_due=time.monotonic()+.06;n.condition.notify_all()
        for i in range(20,30):offer(i)
        wait_for(lambda:n.preprocessed==1)
        assert n.calls == [29] and n.prepared[1]==29 and n.replaced_prepared==0
        time.sleep(.03)
        assert n.preprocessed==1
    finally:stop(n,[thread])


def test_workers_keep_rate_latest_frame_and_bounded_preparation():
    n,offer=scheduler()
    threads=[threading.Thread(target=n.prepare),threading.Thread(target=n.work)]
    for t in threads:t.start()
    try:
        offer(1);wait_for(lambda:len(n.published)==1)
        for i in range(2,20):offer(i)
        wait_for(lambda:len(n.published)==2)
        assert [x[0] for x in n.published[:2]]==[1,19]
        assert n.published[1][1]-n.published[0][1]>=.18
        assert n.preprocessed<=n.processed+1 and n.replaced_prepared==0
        time.sleep(.22)
        assert len(n.published)==2  # no reusing a consumed frame
        assert not n.failure and n.rows[-1]['preparation_demand_driven']
    finally:stop(n,threads)


def test_preprocessing_failure_and_idle_stop_are_bounded():
    n,offer=scheduler(broken=True)
    thread=threading.Thread(target=n.prepare);thread.start()
    offer(1);wait_for(n.finish.is_set)
    stop(n,[thread])
    assert 'injected preprocessing failure' in n.failure and not n.published
    n,_=scheduler()
    threads=[threading.Thread(target=n.prepare),threading.Thread(target=n.work)]
    for t in threads:t.start()
    stop(n,threads)


@pytest.mark.parametrize('pose_front,cloud_front,image_front,reason', [
    (1_149_999_999,1_000_000_000,1_000_000_000,'pose'),
    (1_150_000_000,999_999_999,1_000_000_000,'cloud'),
    (1_149_999_999,999_999_999,1_000_000_000,'cloud+pose'),
    (1_150_000_000,1_000_000_000,999_999_999,'image'),
    (1_150_000_000,1_000_000_000,1_000_000_000,None)])
def test_mapping_wait_reasons_preserve_exact_readiness(pose_front,cloud_front,image_front,reason):
    from native_node import LiveMap
    from dual_fusion import RefinementBuffer
    from sensor_msgs.msg import Image
    msg=Image();msg.header.stamp.sec=1
    n=NS(nav_lock=threading.Lock(),cache_lock=threading.Lock(),nav=NS(poses=[(pose_front,)]),
         clouds={cloud_front:None},camera=NS(max_delta=60_000_000,lock=threading.Lock(),images=[(image_front,)]),
         pending=deque([(msg,0)]),replaced=0,refinements=RefinementBuffer(.75),
         ready_since={},selected_stamp=-1,selected_branch='segformer',last_wait=time.monotonic())
    result=LiveMap.choose_ready(n)
    if reason:
        assert result is None and n.wait_reason==reason and len(n.pending)==1
    else:
        assert result[0] is msg and not n.pending
