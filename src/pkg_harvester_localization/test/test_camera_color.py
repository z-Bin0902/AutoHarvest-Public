from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import pytest,yaml
from pkg_harvester_localization.camera_color import CameraColorizer
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from pkg_harvester_localization.harvest_map import CameraColorMap


def cfg():
    c=yaml.safe_load((Path(__file__).parents[1]/'config/harvest_navigation.yaml').read_text());c['self_filter']['enabled']=False
    return c


def image(t,wrong=False):
    a=np.empty((1240,1624,3),np.uint8);a[:]=[21,78,142]
    return S(header=S(stamp=S(sec=t//10**9,nanosec=t%10**9),frame_id='bad' if wrong else 'camera_optical_link'),width=1624,height=1240,encoding='rgb8',is_bigendian=0,step=1624*3,data=a.tobytes())


def test_pair_wait_limit_and_bounded_buffer():
    c=CameraColorizer(cfg())
    with pytest.raises(PoseSupportError):c.pair(1000000000)
    c.add_image(image(990000000))
    with pytest.raises(PoseSupportError):c.pair(1000000000)
    c.add_image(image(1008000000));assert c.pair(1000000000)[0]==1008000000
    with pytest.raises(PoseSupportError):c.pair(500000000)
    for k in range(40):c.add_image(image(2000000000+k*100000000))
    assert len(c.images)==32
    c.add_image(image(8000000000,wrong=True));assert c.rejected==1


def test_visibility_roi_and_source_rgb():
    c=CameraColorizer(cfg());t=1000000000;c.add_image(image(t+8000000))
    # The first two points share an optical ray. The others lie outside the image,
    # below the selected ROI, or behind the camera under any supported mount.
    optical=np.array([[.1,.04,10],[.2,.08,20],[-10,0,10],[0,2,10],[0,0,-5]])
    world=np.column_stack(((optical-c.translation)@c.rotation,[40,30,20,10,0])).astype(np.float32)
    c.clouds[t]=(2,np.arange(len(world)))
    w,o,rgb,src=c.colorize(t,world,np.zeros((len(world),3)),np.full(len(world),t,np.int64),lambda _: (np.zeros(3),np.eye(3)))
    assert len(w)==1 and src['point_index'].tolist()==[0]
    assert np.array_equal(w,world[:1]) and rgb.tolist()==[[21,78,142]]
    assert src['camera_stamp_ns'][0]==t+8000000 and src['cloud_index'][0]==2
    m=CameraColorMap(cfg());m.observe(w,o,1.,rgb,src);a=m.arrays('current')
    assert a['rgb_valid'].all() and np.array_equal(a['rgb'],rgb)
    c.discard(t);assert not c.clouds


def test_saved_projection_and_explicit_mount_precedence():
    from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry
    root = Path(__file__).resolve().parents[2]
    active = load_mount_geometry(root/'autohar_lidar_camera_preview/config/rigid_mount.yaml')
    default = CameraColorizer(cfg())
    saved = dict(default.projection, extrinsics_source='archived_parallel_mount',
                 r_camera_lidar=[0.,-1.,0.,0.,0.,-1.,1.,0.,0.],
                 camera_center_in_lidar_m=[0.,0.,-.125], t_camera_lidar_m=[0.,-.125,0.])
    replay = CameraColorizer(cfg(), projection=saved)
    assert replay.projection == saved
    overridden = CameraColorizer(cfg(), projection=saved, mount=active)
    assert overridden.projection == default.projection
    assert saved['extrinsics_source'] == 'archived_parallel_mount'


def test_camera_pose_failure_cannot_insert_uncolored_geometry():
    c=CameraColorizer(cfg());t=1000000000;c.add_image(image(t+8000000));c.clouds[t]=(0,np.array([0]))
    def missing(_):raise PoseSupportError('no camera-time pose')
    with pytest.raises(PoseSupportError,match='camera-time'):
        c.colorize(t,np.array([[10,0,-.125,1.]],np.float32),np.zeros((1,3)),np.array([t]),missing)
