"""Meaningful CPU regression for semantic changes, geometry and ESKF math."""
from bindings import *
import unittest,copy
import numpy as np
from scipy.spatial.transform import Rotation
from semantic_core import Observation
from semantic_v3 import *
from semantic_fast import SemanticMap
from heading_filter import HeadingESKF,gnss_covariance,wrap
from incremental_geometry import IncrementalGeometry,pack,unpack
from pkg_harvester_localization.harvest_map import HarvestMap
from fast_transform import fused_transform
from pkg_harvester_localization.navigation_stream import NavigationMap
from types import SimpleNamespace

class Rules(unittest.TestCase):
    def setUp(self):self.m=SemanticMap(UpdateConfig(),model_id='synthetic',frame_id='enu',origin=[0,0,0],session='s')
    def obs(self,t,p=None,xyz=None,chain=0):
        p=p or [.97,.01,.01,.01];xyz=xyz or [[.1,.1,.1]];n=len(xyz);ns=round(t*1e9)
        return Observation(str(ns),ns,'s','synthetic','enu',(0,0,0),chain,np.asarray(xyz),np.tile(p,(n,1)),
            np.tile([1,1],(n,1)).astype(np.int64),np.ones(n,bool),np.arange(n),np.full(n,ns,np.int64),
            dict(camera_stamp_ns=ns,lidar_stamp_ns=ns))
    def test_zero_and_duplicate(self):
        o=self.obs(1,xyz=[[.1,.1,.1]]*20);self.m.observe(o);self.m.observe(o)
        r=self.m.records[(0,0,0)];self.assertEqual(r['semantic'],0);self.assertEqual(r['total'],1)
    def test_weak_does_not_reset_new_evidence(self):
        self.m.observe(self.obs(1))
        for t in range(2,13):self.m.observe(self.obs(t,[.01,.01,.97,.01] if t%2==0 else [.26,.24,.26,.24]))
        r=self.m.records[(0,0,0)];self.assertEqual(r['semantic'],2);self.assertGreater(r['switches'],0)
    def test_current_probability_not_stale(self):
        self.m.observe(self.obs(1));self.m.observe(self.obs(1.1,[.01,.01,.97,.01]))
        r=self.m.records[(0,0,0)];self.assertLess(r['confidence'],.97);self.assertEqual(r['latest_candidate'],2)
    def test_unobserved_retains_state(self):
        self.m.observe(self.obs(1));before=copy.deepcopy(self.m.records[(0,0,0)])
        self.m.observe(self.obs(100,xyz=[[3.,3.,3.]]));self.assertEqual(before,self.m.records[(0,0,0)])
    def test_weak_hit_does_not_refresh_semantic_age(self):
        self.m.observe(self.obs(1));self.m.observe(self.obs(40,[.26,.24,.26,.24]))
        s=self.m.state((0,0,0),40_000_000_000);self.assertTrue(s['flags']&AGED);self.assertEqual(s['last_valid_ns'],1_000_000_000)
    def test_clear_reobserve_no_harvest(self):
        self.m.observe(self.obs(1));self.m.clear([(0,0,0)],2_000_000_000)
        r=self.m.records[(0,0,0)];self.assertFalse(r['active']);self.assertEqual(r['semantic'],0)
        self.m.observe(self.obs(3,[.01,.01,.97,.01]));self.assertTrue(r['active']);self.assertEqual(r['semantic'],2)
    def test_planar_height_transition(self):
        self.m.planar=True;self.m.observe(self.obs(1,xyz=[[.1,.1,1.2]]))
        for t in [2,3]:self.m.observe(self.obs(t,[.01,.01,.97,.01],xyz=[[.1,.1,-.4]]))
        self.assertEqual(len(self.m.records),1);self.assertEqual(self.m.records[(0,0,0)]['semantic'],2)
    def test_gap_and_invalid_pose(self):
        self.m.observe(self.obs(1));o=self.obs(2,[.01,.01,.97,.01]);o.pose_valid=False
        self.assertFalse(self.m.observe(o)['accepted']);self.assertEqual(self.m.records[(0,0,0)]['semantic'],0)
        self.m.observe(self.obs(3,[.01,.01,.97,.01],chain=1));self.assertEqual(self.m.records[(0,0,0)]['semantic'],2)
    def test_coordinate_contract(self):
        o=self.obs(1);o.compensation='raw_lidar';self.assertRaises(ValueError,self.m.observe,o)
    def test_pair_limit(self):
        o=self.obs(1);o.source['lidar_stamp_ns']+=61_000_000;self.assertFalse(self.m.observe(o)['accepted'])

class Navigation(unittest.TestCase):
    def setUp(self):
        self.p=read(ROOT/'config/run.json')['navigation']['fusion']
        self.e=HeadingESKF(np.zeros(3),np.zeros(3),Rotation.from_euler('xyz',[.2,-.3,1.]).as_matrix(),self.p)
    def test_heading_jacobian(self):
        yaw,H=self.e.heading_observation();base=self.e.r.copy();numeric=[]
        for i in range(3):
            d=np.zeros(3);d[i]=1e-6;self.e.r=base@Rotation.from_rotvec(d).as_matrix()
            y,_=self.e.heading_observation();numeric.append(wrap(y-yaw)/1e-6)
        np.testing.assert_allclose(H[0,6:9],numeric,atol=1e-6)
    def test_heading_wrap_and_covariance(self):
        self.e.r=Rotation.from_euler('z',np.deg2rad(179)).as_matrix()
        r=self.e.update_heading(359.,1.);self.assertAlmostEqual(r['residual_deg'],2.,places=5);self.assertTrue(r['used'])
        self.assertGreaterEqual(np.linalg.eigvalsh(self.e.P).min(),-1e-10)
    def test_heading_outlier(self):
        self.e.r=np.eye(3);self.assertFalse(self.e.update_heading(90.,1.)['used'])
    def test_reported_quality_degrades_weight(self):
        n=dict(latitude_deg=47.,longitude_deg=133.,ecef_std_m=[.01]*3,velocity_std_mps=[.01]*3,hdop=1.)
        a,_=gnss_covariance(n,self.p);n.update(hdop=4.,ecef_std_m=[.5]*3);b,_=gnss_covariance(n,self.p)
        self.assertTrue(np.all(np.diag(b)>np.diag(a)))
        self.assertLess(a[0,0],.1**2)

class Geometry(unittest.TestCase):
    def test_world_transform_equivalence(self):
        cfg=read(ROOT/'config/run.json')['navigation'];rng=np.random.default_rng(8)
        poses=[(i*20_000_000,0,rng.normal(size=3),Rotation.from_rotvec(rng.normal(size=3)*.1).as_quat()) for i in range(20)]
        nav=SimpleNamespace(cfg=cfg,poses=poses)
        from types import MethodType
        nav.fused_lidar_poses=MethodType(NavigationMap.fused_lidar_poses,nav)
        times=rng.integers(0,380000001,10000,dtype=np.int64);points=rng.normal(size=(10000,4)).astype(np.float32)*10
        a,ao=NavigationMap.fused_transform(nav,points,times);b,bo=fused_transform(nav,points,times)
        np.testing.assert_allclose(a,b,atol=2e-6);np.testing.assert_allclose(ao,bo,atol=1e-12)
        nav.poses[10]=(nav.poses[10][0],1,*nav.poses[10][2:])
        self.assertRaises(Exception,fused_transform,nav,points,times)
    def test_packed_keys(self):
        a=np.array([[-100,20,-3],[0,0,0],[50000,-50000,1000]]);np.testing.assert_array_equal(a,unpack(pack(a)))
    def test_original_geometry_equivalence(self):
        cfg=read(ROOT/'config/run.json')['navigation'];a=HarvestMap(cfg);b=IncrementalGeometry(cfg)
        rng=np.random.default_rng(4)
        for t in range(8):
            x=np.column_stack([rng.uniform(3,15,300),rng.uniform(-2,2,300),rng.uniform(-1,1,300),rng.uniform(0,255,300)]).astype(np.float32)
            o=np.zeros((len(x),3));a.observe(x,o,t);b.observe(x,o,t)
            self.assertEqual(set(a.current),set(b.current));self.assertEqual(a.cleared,b.cleared);self.assertEqual(a.clear_votes,b.clear_votes)
            for k in a.current:np.testing.assert_allclose(a.current[k][0],b.current[k][0],atol=1e-6)

if __name__=='__main__':unittest.main(verbosity=2)
