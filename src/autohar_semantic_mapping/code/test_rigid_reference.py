"""Physical-direction assertions, real pose support, and old/new numerical equivalence."""
from bindings import *
import unittest,copy,tempfile,csv
import numpy as np
from scipy.spatial.transform import Rotation
from rigid_reference import (reference_from_antenna,reference_state,initialized,
    ReferenceBuffer,contract,validate_contract)
from heading_filter import HeadingESKF
from pkg_harvester_localization.inertial_filter import ESKF as OriginalESKF
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from pkg_harvester_localization.harvest_map import mount_rotation
from fast_transform import fused_transform
from types import SimpleNamespace


class References(unittest.TestCase):
    def setUp(self):
        self.cfg=read(ROOT/'config/run.json')['navigation']
        self.protocol=copy.deepcopy(self.cfg['fusion'])
        self.protocol['vehicle_forward_in_imu']=mount_rotation(self.cfg).T@np.array([1.,0.,0.])
        self.ant=np.array([12.,-7.,3.])

    def attitude(self,yaw,roll=0,pitch=0):
        return Rotation.from_euler('zyx',[yaw,pitch,roll],degrees=True)*Rotation.from_euler('y',13,degrees=True)

    def pose(self,yaw,t=1,chain=0):
        r=self.attitude(yaw);p=reference_from_antenna(self.ant,r.as_matrix(),self.cfg['imu_to_left_antenna_m'],[0,0,0])
        return [t,chain,p,r.as_quat()]

    def local_lidar(self):
        """LiDAR relative to the position antenna in the IMU frame, from the configured lever arms."""
        return np.array(self.cfg['lidar_in_imu_m'],float)-np.array(self.cfg['imu_to_left_antenna_m'],float)

    def test_north_south_east_west_right_side(self):
        local=self.local_lidar()
        for yaw in [0,90,180,-90]:
            want=self.attitude(yaw).apply(local)
            s=reference_state(*self.pose(yaw),self.cfg)
            np.testing.assert_allclose(s['offset_from_antenna_enu']['lidar'],want,atol=1e-9)
            # The lateral lever arm keeps its side (vehicle left = +y) at every heading.
            forward=np.array([np.cos(np.deg2rad(yaw)),np.sin(np.deg2rad(yaw)),0])
            left=np.cross([0,0,1],forward)
            self.assertAlmostEqual(np.dot(np.array(s['points']['lidar'])-self.ant,left),local[1])

    def test_half_turn_rotates_horizontal_not_vertical(self):
        a=reference_state(*self.pose(23),self.cfg)['offset_from_antenna_enu']['lidar']
        b=reference_state(*self.pose(203),self.cfg)['offset_from_antenna_enu']['lidar']
        np.testing.assert_allclose(a[:2],-np.array(b[:2]),atol=1e-12)
        self.assertAlmostEqual(a[2],b[2])

    def test_wrap_is_continuous_and_reverse_velocity_does_not_flip(self):
        a=reference_state(*self.pose(179.999),self.cfg)['points']['lidar']
        b=reference_state(*self.pose(-179.999),self.cfg)['points']['lidar']
        self.assertLess(np.linalg.norm(np.array(a)-b),.00003)
        row=self.pose(40);r=Rotation.from_quat(row[3]).as_matrix()
        for v in [[1,0,0],[-1,0,0]]:
            e=HeadingESKF(row[2],np.array(v,dtype=float),r,self.protocol)
            np.testing.assert_allclose(e.observation(np.zeros(3))[0][:3],self.ant,atol=1e-12)

    def test_full_attitude_rigidity_and_inverse(self):
        for yaw,roll,pitch in [(30,8,5),(-70,-12,3),(160,5,-9)]:
            r=self.attitude(yaw,roll,pitch)
            p=reference_from_antenna(self.ant,r.as_matrix(),self.cfg['imu_to_left_antenna_m'],[0,0,0])
            s=reference_state(1,0,p,r.as_quat(),self.cfg)
            np.testing.assert_allclose(s['points']['antenna'],self.ant,atol=1e-12)
            local=r.inv().apply(np.array(s['points']['lidar'])-self.ant)
            np.testing.assert_allclose(local,self.local_lidar(),atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(s['offset_from_antenna_enu']['lidar']),np.linalg.norm(self.local_lidar()))

    def test_initialization_and_observation_heading_offset_once(self):
        for yaw in [0,90,180,-90]:
            r=self.attitude(yaw);raw=(-yaw)%360
            nav=[dict(stamp_ns=1,heading_deg=(raw-self.cfg['gnss_heading_offset_deg'])%360,
                      position_enu_m=self.ant,velocity_enu_mps=[.3,.1,0])]
            z=dict(stamp_ns=np.array([1]),quat=r.as_quat()[None,:],gyro=np.zeros((1,3)))
            p,v,R,_=initialized(z,nav,self.protocol)
            state=HeadingESKF(p,v,R,self.protocol)
            np.testing.assert_allclose(state.observation(np.zeros(3))[0],np.r_[self.ant,[.3,.1,0]],atol=1e-12)
            np.testing.assert_allclose(R@self.protocol['vehicle_forward_in_imu'],
                                       [np.cos(np.deg2rad(yaw)),np.sin(np.deg2rad(yaw)),0],atol=1e-12)

    def test_new_observation_matches_original_with_rotation_velocity(self):
        rng=np.random.default_rng(11)
        for _ in range(50):
            args=[rng.normal(size=3),rng.normal(size=3),Rotation.random(random_state=rng).as_matrix(),self.protocol]
            a=HeadingESKF(*args);b=OriginalESKF(*args);a.bg=b.bg=rng.normal(size=3)*.03
            w=rng.normal(size=3);za,ha=a.observation(w);zb,hb=b.observation(w)
            np.testing.assert_allclose(za,zb,atol=1e-12);np.testing.assert_allclose(ha,hb,atol=1e-12)

    def test_map_time_separate_from_latest_and_native_map_uses_same_reference(self):
        rows=[self.pose(0,1000000000),self.pose(15,1020000000),self.pose(30,1040000000)]
        b=ReferenceBuffer(self.cfg);b.add(rows);s,error=b.at(1010000000)
        self.assertIsNone(error);self.assertEqual(s['stamp_ns'],1010000000)
        self.assertEqual(b.latest()['stamp_ns'],1040000000)
        world,origins=fused_transform(SimpleNamespace(poses=rows,cfg=self.cfg),np.zeros((1,4),np.float32),np.array([1010000000]))
        np.testing.assert_allclose(origins[0],s['points']['lidar'],atol=1e-12)
        np.testing.assert_allclose(world[0,:3],s['points']['lidar'],atol=1e-6)

    def test_no_latest_fallback_across_gap_or_missing_support(self):
        b=ReferenceBuffer(self.cfg);b.add([self.pose(0,1000000000,0),self.pose(180,1020000000,1)])
        self.assertIsNone(b.at(1010000000)[0]);self.assertIsNone(b.at(900000000)[0])
        self.assertIsNone(b.at(1100000000)[0]);self.assertIsNotNone(b.latest())
        self.assertEqual(b.at(1000000000)[0]['chain'],0)

    def test_reference_contract_rejects_double_translation_input(self):
        d=contract(self.cfg['frame_id']);validate_contract(d,self.cfg['frame_id'])
        for key,value in [('position_reference','lidar_origin'),('rotation_from','vehicle'),('frame_id','other')]:
            wrong=dict(d);wrong[key]=value
            with self.assertRaises(ValueError):validate_contract(wrong,self.cfg['frame_id'])
        with self.assertRaises(ValueError):validate_contract({},self.cfg['frame_id'])

    def test_real_saved_pose_references_match_native_world_transform(self):
        source=Path('/home/router/Data/semantic_mapping_v3_20261027T074903Z/results/bag_20261027T095509Z/navigation/trajectory.csv')
        with source.open() as f:raw=list(csv.DictReader(f))
        rows=[(int(v['stamp_ns']),int(v['chain_id']),np.array([float(v[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']]),
               np.array([float(v[k]) for k in ['qx','qy','qz','qw']])) for v in raw]
        checked=0
        for i in range(0,len(rows)-1,31):
            pair=rows[i:i+2]
            if pair[0][1]!=pair[1][1] or pair[1][0]-pair[0][0]>110000000:continue
            b=ReferenceBuffer(self.cfg);b.add(pair);t=(pair[0][0]+pair[1][0])//2;s,error=b.at(t)
            self.assertIsNone(error)
            _,origins=fused_transform(SimpleNamespace(poses=pair,cfg=self.cfg),np.zeros((1,4),np.float32),np.array([t]))
            np.testing.assert_allclose(origins[0],s['points']['lidar'],atol=1e-10);checked+=1
        self.assertGreater(checked,80)

if __name__=='__main__':unittest.main(verbosity=2)
