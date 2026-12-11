"""Parity checks for the online mapping and segmentation CPU kernels."""
import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import Image
import perception_native as native
from pkg_harvester_localization.camera_color import CameraColorizer


def camera(kernel, roi=5):
    cam = object.__new__(CameraColorizer)
    cam.kernels = kernel
    cam.width, cam.height, cam.roi_bottom = 9, 8, roi
    cam.rotation, cam.translation = np.eye(3), np.zeros(3)
    cam.projection = dict(fx=1., fy=1., cx=0., cy=0.)
    cam.cfg = dict(range_m=[.5, 50.], mount_rpy_deg=[0., 0., 0.],
                   self_filter={'enabled': False})
    return cam


@pytest.mark.skipif(native.kernels is None, reason='native perception library unavailable')
@pytest.mark.parametrize('boxes', [[], [[-1,-2,-2,1,2,2], [1,-1,-1,1.25,1,1]]])
def test_scan_ranges_boxes_and_input_order(boxes):
    ref, fast = camera(None), camera(native.kernels)
    rng = np.random.default_rng(47)
    points = rng.normal(size=(200, 4)).astype(np.float32)
    points[:10] = [[.5,0,0,1],[50,0,0,1],[np.nextafter(np.float32(.5),np.float32(0)),0,0,1],
                   [np.nextafter(np.float32(50),np.float32(51)),0,0,1],[1,0,0,1],
                   [-1,0,0,1],[1.25,0,0,1],[1.25,0,0,np.nan],[np.nan,0,0,1],[2,0,0,1]]
    times = np.ones(2*len(points),dtype=np.float64)[::2]
    times[9] = np.inf
    cfg = dict(range_m=[.5, 50.], self_filter=dict(enabled=bool(boxes),
               boxes=[dict(min_m=b[:3],max_m=b[3:]) for b in boxes]))
    if boxes:
        import json
        from ament_index_python.packages import get_package_share_directory
        from pathlib import Path
        real = json.loads((Path(get_package_share_directory('pkg_harvester_walk_runtime'))/
                           'config/sensors.json').read_text())['navigation']
        cfg = {**real, **cfg}
    ref.cfg = fast.cfg = cfg
    for p, t in [(points,times),(points[::-1],times[::-1]),(points[:0],times[:0]),
                 (points.astype(np.float64),times)]:
        ri, rr = ref._scan_indices(p,t)
        fi, fr = fast._scan_indices(p,t)
        assert rr == fr
        np.testing.assert_array_equal(ri, fi)


@pytest.mark.skipif(native.kernels is None, reason='native perception library unavailable')
@pytest.mark.parametrize('roi',[5,8])
def test_depth_rounding_occlusion_and_roi(roi):
    ref, fast = camera(None,roi), camera(native.kernels,roi)
    xs = np.array([-.5, np.nextafter(-.5,-1.), .5, 1.5, 2.5, 3.5, 7.5, 8.5, 9.5])
    points = np.column_stack([xs, np.full(len(xs),2.), np.ones(len(xs))])
    # A closer point just below an odd ROI still occludes the point above it.
    edge = np.array([[12.,8.,2.],[6.,5.,1.],[2.,1.,.5],[2.,1.,np.nextafter(.5,1.)],
                     [50.,50.,50.],[50.,50.,np.nextafter(50.,51.)],[np.nan,5.,1.]])
    eps_depth = 1. + .15 + .003 * 1.
    edge = np.vstack([edge, [3.,1.,1.],
                      [3.*eps_depth, eps_depth, eps_depth],
                      [1e307,2.,1.]])
    with np.errstate(over='ignore',invalid='ignore'):
        for local in [np.vstack([points,edge]),points[:0],edge[::-1]]:
            old = ref._visible_pixels(local)
            new = fast._visible_pixels(local)
            for x,y in zip(old,new): np.testing.assert_array_equal(x,y)
        assert len(fast._visible_pixels(edge[:2])[0]) == (0 if roi==5 else 1)
    for attr,value in [('fx',0.),('fy',-1.)]:
        fast.projection[attr] = value
        with pytest.raises(ValueError,match='positive'): fast._visible_pixels(points)
        fast.projection[attr] = 1.


@pytest.mark.parametrize('use_native',[True,False])
def test_all_rgb_bytes_own_exact_chw(monkeypatch,use_native):
    if use_native and native.kernels is None:
        pytest.skip('native perception library unavailable')
    if not use_native: monkeypatch.setattr(native,'kernels',None)
    mean = np.array([.485,.456,.406],np.float32)
    std = np.array([.229,.224,.225],np.float32)
    base = np.arange(256,dtype=np.uint8)
    rgb = np.stack([base,base[::-1],np.roll(base,51)],axis=1)[None,::-1,:]
    expected = np.ascontiguousarray(((rgb.astype(np.float32)/255.-mean)/std).transpose(2,0,1))
    actual = native.normalize_chw(rgb,native.normalization_table(mean,std))
    assert actual.flags.c_contiguous and actual.tobytes()==expected.tobytes()


@pytest.mark.parametrize('layout',['contiguous','strided','big_endian'])
def test_ros_logits_payload_is_owned_and_byte_identical(layout):
    data = np.arange(60,dtype=np.float32).reshape(3,5,4)
    if layout=='strided': data=data[:,::-1]
    if layout=='big_endian': data=data.astype('>f4')
    expected=data.astype('<f4',copy=False).tobytes()
    msg=Image(height=3,width=5,encoding='32FC4',step=80)
    msg.data=native.logits_bytes(data)
    data[...] = -1
    assert bytes(deserialize_message(serialize_message(msg),Image).data)==expected


def test_map_worker_wakes_at_rate_deadline_and_rechecks_readiness(monkeypatch):
    from collections import deque
    from io import StringIO
    from threading import Event
    from types import SimpleNamespace as NS
    import native_node

    class Clock:
        now = 10.
        def monotonic(self): return self.now
        def monotonic_ns(self): return round(self.now*1e9)

    clock = Clock()
    waits, checks = [], []
    class Condition:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def wait(self, timeout):
            waits.append(timeout)
            clock.now += timeout

    node = NS(selected_ready_ns=None, prefetch_cloud=None, prefetch_stamp=None, camera=NS(prepared_scan=None),
              failure=None, finish=Event(), condition=Condition(), pending=deque([1]),
              rows=[], frame_file=StringIO(), context=NS(ok=lambda:False),
              cfg={'map_rate_hz':5.}, replaced=0)
    def choose():
        checks.append(clock.now)
        if len(checks)==2:
            node.finish.set()
            return None
        return Image(), clock.monotonic_ns()
    def reject(stamp):
        clock.now += .198
        raise native_node.PoseSupportError('missing pose support')

    node.choose_ready=choose
    node.geometry_for=reject
    monkeypatch.setattr(native_node,'time',clock)
    native_node.LiveMap.mapping_work(node)
    assert waits==pytest.approx([.002])
    assert checks==pytest.approx([10.,10.2])
    assert len(node.rows)==1 and node.rows[0]['accepted'] is False

def test_prefetched_cloud_has_no_provenance_until_selected_and_uses_object_identity():
    from types import SimpleNamespace as NS
    cam=camera(None)
    cam.clouds={};cam.cloud_sequence=10;cam.prefetch_used=0;cam.prepared_cloud=cam.prepared_scan=None
    payloads=[]
    def prepare(msg):
        payloads.append(msg)
        if msg is bad:raise ValueError('bad selected scan')
        return [msg],[1],0,[4]
    cam.prepare_scan=prepare
    def msg():
        return NS(header=NS(stamp=NS(sec=1,nanosec=0)))
    a,b,bad=msg(),msg(),msg()
    assert cam.prefetch_scan(a) and not cam.clouds and cam.cloud_sequence==10
    points,times,_=cam.select_scan(a)
    assert points[0] is a and times==[1] and len(payloads)==1
    assert cam.cloud_sequence==11 and cam.clouds[10**9]==(10,[4])
    assert cam.prefetch_scan(a)
    assert cam.select_scan(b)[0][0] is b and len(payloads)==3
    assert not cam.prefetch_scan(bad)
    with pytest.raises(ValueError,match='bad selected scan'):cam.select_scan(bad)
