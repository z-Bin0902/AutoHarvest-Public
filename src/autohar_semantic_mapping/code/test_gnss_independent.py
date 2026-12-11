"""GNSS block gating must not discard good position with a bad speed."""
import copy
import numpy as np
from bindings import WS, read
from heading_filter import HeadingESKF
from pose_quality import DEFAULTS
from navigation_v4 import NavigationMap

def estimator():
    protocol=read(WS/'src/pkg_harvester_walk_runtime/config/sensors.json')['navigation']['fusion']
    ek=HeadingESKF(np.zeros(3),np.zeros(3),np.eye(3),protocol)
    ek.Rm=np.eye(6)*.05**2
    return ek

def test_bad_velocity_keeps_position():
    ek=estimator();z=ek.observation(np.zeros(3))[0];z[:3]+=.02;z[3:]+=10.
    result=ek.update_split(z,np.zeros(3))
    assert result['position_used'] and not result['velocity_used']
    assert np.linalg.norm(ek.p)>0 and np.linalg.norm(ek.v)<.01
    assert np.linalg.eigvalsh(ek.P).min()>-1e-10

def test_bad_position_keeps_velocity():
    ek=estimator();z=ek.observation(np.zeros(3))[0];z[:3]+=10.;z[3:]+=.02
    result=ek.update_split(z,np.zeros(3))
    assert not result['position_used'] and result['velocity_used']

def test_rejected_measurements_keep_prediction_and_covariance():
    ek=estimator();p=ek.p.copy();cov=ek.P.copy();z=ek.observation(np.zeros(3))[0]+100
    result=ek.update_split(z,np.zeros(3))
    assert not result['position_used'] and not result['velocity_used']
    np.testing.assert_array_equal(ek.p,p);np.testing.assert_array_equal(ek.P,cov)

def test_prediction_eligibility_still_expires_and_covariance_blocks():
    from types import SimpleNamespace
    policy={**DEFAULTS,**read(WS/'src/pkg_harvester_walk_runtime/config/sensors.json')['navigation']['pose_quality']}
    ek=estimator();ek.P[6:9,6:9]=np.eye(3)*np.deg2rad(.5)**2
    obj=SimpleNamespace(state_time=1_200_000_000,ek=ek,last_position_fix=1_000_000_000,last_heading_fix=1_000_000_000,
        join_ok=True,active_gap=None,good_fixes=3,required_fixes=3,last_gap_end=None,policy=policy,chain=0,gnss_priority=True)
    assert NavigationMap.quality_at_state(obj)['map_eligible']
    obj.state_time=2_000_000_000
    q=NavigationMap.quality_at_state(obj);assert not q['map_eligible'] and not q['drive_eligible']
    obj.state_time=1_200_000_000;ek.P[0,0]=4.
    assert not NavigationMap.quality_at_state(obj)['map_eligible']
