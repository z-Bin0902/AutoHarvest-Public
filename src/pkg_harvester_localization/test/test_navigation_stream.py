import copy,csv,json
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import pytest,yaml
from scipy.spatial.transform import Rotation
from pkg_harvester_localization.navigation_stream import NavigationMap
from pkg_harvester_localization.harvest_geometry import PoseSupportError

def config():
    return yaml.safe_load((Path(__file__).parents[1]/'config/harvest_navigation.yaml').read_text())
def header(t):return S(stamp=S(sec=t//10**9,nanosec=t%10**9))
def imu(t):
    r=Rotation.from_euler('y',np.deg2rad(13));q=r.as_quat();a=r.inv().apply([0.,0.,9.81])
    return S(header=header(t),orientation=S(x=q[0],y=q[1],z=q[2],w=q[3]),orientation_covariance=[0.]*9,angular_velocity=S(x=0.,y=0.,z=0.),linear_acceleration=S(x=a[0],y=a[1],z=a[2]))
def gnss(t):
    return S(header=header(t),source_time_valid=True,position_type=4,heading_flag_raw=4,satellites_used=20,heading_deg=180.,latitude_deg=40.,longitude_deg=116.,ellipsoid_height_m=50.,velocity_east_mps=0.,velocity_north_mps=0.,velocity_up_mps=0.,velocity_east_std_mps=.1,velocity_north_std_mps=.1,velocity_up_std_mps=.1)
def events(duration=2.,gap=None):
    base=1_700_000_000_000_000_000;out=[]
    for t in range(0,round(duration*1e9),2000000):
        if gap and gap[0]*1e9<=t<gap[1]*1e9:continue
        # Corrected IMU time remains base+t, preserving configured -3ms.
        out.append((base+t+50_000_000,'imu',imu(base+t+3_000_000)))
    for t in range(0,round(duration*1e9),200000000):out.append((base+t+90_000_000,'gnss',gnss(base+t)))
    return sorted(out,key=lambda x:x[0])
def feed(core,ev):
    for arrival,kind,msg in ev:core.push(kind,msg,arrival)

def test_new_origin_and_stationary_fusion(tmp_path):
    c=NavigationMap(config(),'fused',tmp_path/'new');feed(c,events());c.finish()
    assert c.cfg['geodetic_origin']==[40.,116.,50.]
    assert c.counts['initializations']==1 and c.counts['updates_used']>0
    assert np.linalg.norm(c.ek.p+c.ek.r@np.array(c.cfg['imu_to_left_antenna_m']))<1e-8
    front=c.ek.r@np.array([np.cos(np.deg2rad(13)),0.,np.sin(np.deg2rad(13))])
    yaw=np.pi-np.deg2rad(180.-c.cfg['gnss_heading_offset_deg']) # raw 180 deg; heading constant applied once
    assert np.allclose(front,[np.cos(yaw),np.sin(yaw),0.],atol=1e-8)
    assert np.linalg.norm(c.ek.v)<1e-8 and np.isfinite(c.ek.P).all();c.close()

def test_prefix_does_not_use_future_messages(tmp_path):
    full=NavigationMap(config(),'fused',tmp_path/'full');prefix=NavigationMap(config(),'fused',tmp_path/'prefix');ev=events(3.)
    feed(full,ev);feed(prefix,[e for e in ev if e[0]<=ev[0][0]+1_500_000_000]);full.tf.flush();prefix.tf.flush()
    a=list(csv.reader((tmp_path/'full/trajectory.csv').open()));b=list(csv.reader((tmp_path/'prefix/trajectory.csv').open()));assert len(b)>2;assert a[:len(b)]==b
    full.close();prefix.close()

def test_real_gap_resets_without_bridge(tmp_path):
    c=NavigationMap(config(),'fused',tmp_path/'gap');feed(c,events(3.,(1.,1.4)));c.finish()
    assert c.counts['imu_gaps']==1 and c.counts['initializations']==2
    rows=list(c.poses);assert len({r[1] for r in rows})==2
    before=max(r[0] for r in rows if r[1]==0);after=min(r[0] for r in rows if r[1]==1)
    with pytest.raises(PoseSupportError):c.fused_transform(np.ones((1,4)),np.array([(before+after)//2],dtype=np.int64))
    assert after-before>=900_000_000;c.close()

def test_late_imu_fails_visibly(tmp_path):
    c=NavigationMap(config(),'fused',tmp_path/'late');ev=events(1.);feed(c,ev)
    with pytest.raises(ValueError,match='beyond reorder'):c.push('imu',ev[0][2],ev[-1][0]+1)
    assert c.counts['late_imu']==1;c.close()

def test_old_output_is_never_overwritten(tmp_path):
    directory=tmp_path/'existing';directory.mkdir()
    with pytest.raises(FileExistsError):NavigationMap(config(),'direct',directory)

def test_annotations_require_shared_origin(tmp_path):
    cfg=config();cfg['annotations']='some-existing-map.json'
    with pytest.raises(ValueError,match='configured shared'):NavigationMap(cfg,'direct',tmp_path/'bad')


def test_clock_ahead_of_imu_callback_backlog(tmp_path):
    c=NavigationMap(config(),'fused',tmp_path/'callback_order');base=1_700_000_000_000_000_000
    for i in range(6):c.push('imu',imu(base+i*2000000+3000000),base+50000000)
    c.push('gnss',gnss(base+200000000),base+800000000)
    for i in range(6,251):c.push('imu',imu(base+i*2000000+3000000),base+800000000)
    c.push('gnss',gnss(base+600000000),base+800000000)
    assert c.counts['late_imu']==0 and c.counts['imu_gaps']==0
    assert c.counts['gnss_processed']==1;c.close()


def test_map_wait_uses_processed_time_not_advanced_clock(tmp_path):
    c=NavigationMap(config(),'fused',tmp_path/'map_wait');base=1_700_000_000_000_000_000;c.anchor=base
    c.pending.append((base+1_000_000_000,np.array([[1.,0.,0.,1.]],dtype=np.float32),np.array([base+1_050_000_000],dtype=np.int64),0));c.counts['selected_scans']=1
    for _,kind,msg in events(2.):c.push(kind,msg,base+20_000_000_000)
    assert c.counts['late_gnss']==0 and c.counts['accepted_scans']==1 and c.counts['rejected_scans']==0
    assert len(c.poses)>2;c.close()


def test_delayed_gnss_callbacks_preserve_fused_state(tmp_path):
    normal=NavigationMap(config(),'fused',tmp_path/'normal_order');delayed=NavigationMap(config(),'fused',tmp_path/'topic_order');ev=events(2.)
    feed(normal,ev);normal.finish()
    for kind in ['imu','gnss']:
        for _,k,msg in ev:
            if k==kind:delayed.push(k,msg,1_700_000_030_000_000_000)
    delayed.finish()
    assert delayed.counts['late_gnss']==0
    assert np.array_equal(normal.ek.p,delayed.ek.p)
    assert np.array_equal(normal.ek.r,delayed.ek.r)
    assert normal.counts['updates_used']==delayed.counts['updates_used']
    normal.close();delayed.close()
