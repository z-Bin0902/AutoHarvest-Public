from bindings import *
import copy, unittest, math, threading, time
from collections import Counter, deque, OrderedDict
from types import SimpleNamespace
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from vehicle_geometry import from_measurements, world_geometry
from rigid_reference import reference_from_antenna,reference_state,reference_velocity,ReferenceBuffer,contract
from pkg_harvester_localization.harvest_map import mount_rotation
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from fast_transform import fused_transform

def measured_vehicle_archive():
    override = os.environ.get('AUTOHAR_MEASURED_VEHICLE_ARCHIVE')
    if override:
        return Path(override)
    releases = Path(read(ROOT / 'evidence/base_snapshot.json')['base']).parent
    return releases / 'semantic_mapping_measured_vehicle_20261028T092125Z'


class MeasuredVehicleTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read(ROOT/'config/run.json');self.nav=self.cfg['navigation'];self.vehicle=self.cfg['vehicle']
        self.data=read(Path(self.cfg['vehicle_measurement_file']))
    def test_written_measurement_and_derived_values(self):
        self.assertEqual(self.vehicle['measured_values_m'],self.data['values'])
        np.testing.assert_allclose(self.nav['imu_to_left_antenna_m'],[.02249510543438652,.6,-.09743700647852362],atol=1e-14)
        np.testing.assert_allclose(self.nav['imu_to_left_antenna_m'],self.nav['fusion']['lever_arm_imu_to_left_antenna_m'],atol=0)
        self.assertEqual(self.vehicle['effective_cutting_width_m'],2.8)
        self.assertAlmostEqual(self.vehicle['track_outer_width_m'],1.65)
        self.assertEqual(self.vehicle['overall_length_m'],5.4)
        self.assertEqual(self.vehicle['body_length_m'],3.6)
        self.assertEqual(self.vehicle['planning']['body_bounds_C_m'],[-2.,1.6,-1.,1.])
        self.assertFalse(self.vehicle['planning']['pivot_turn_supported'])
        self.assertEqual(self.vehicle['planning']['minimum_left_radius_m'],3.)
        self.assertEqual(self.vehicle['planning']['swath_spacing_m'],2.8)
        self.assertEqual(self.vehicle['planning']['boundary_margin_m'],.03)
        self.assertEqual(self.vehicle['planning']['lateral_error_target_m'],.05)
    def test_input_geometry_ignores_embedded_derived_cache(self):
        data=copy.deepcopy(self.data);data['candidate_geometry']['imu_to_track_contact_midpoint_in_imu_m']=[999,999,999]
        v=from_measurements(data,self.nav,'test')
        np.testing.assert_allclose(v['imu_to_track_contact_midpoint_m'],self.vehicle['imu_to_track_contact_midpoint_m'])
    def test_saved_map_reuse_rejects_sensor_and_origin_changes(self):
        from position_compatibility import validate_coordinate_reuse
        archive = measured_vehicle_archive()
        saved = read(archive / 'results/bag_20261028T105854Z/replay_config.json')
        rear_revision = read(archive / 'config/run.json')
        digest = sha(Path(self.cfg['vehicle_measurement_file']))
        reuse = validate_coordinate_reuse(saved, rear_revision, self.data, digest)
        self.assertTrue(reuse['pose_and_map_coordinates_reusable'])
        self.assertEqual(set(reuse['changed_measurements']), {'body_rear'})
        if saved['projection'] == self.cfg['projection']:
            self.assertTrue(validate_coordinate_reuse(saved, self.cfg, self.data, digest)['pose_and_map_coordinates_reusable'])
        else:
            with self.assertRaisesRegex(ValueError, 'Recorded map contract changed: projection'):
                validate_coordinate_reuse(saved, self.cfg, self.data, digest)
        for key in ['imu_to_left_antenna_m','geodetic_origin']:
            changed=copy.deepcopy(rear_revision);changed['navigation'][key][0]+=.1
            with self.assertRaises(ValueError):validate_coordinate_reuse(saved,changed,self.data,digest)
        with self.assertRaises(ValueError):validate_coordinate_reuse(saved,self.cfg,self.data,'incorrect hash')
    def test_rear_revision_keeps_contact_reference_fixed(self):
        old_data=read(measured_vehicle_archive()/'inputs/autohar_vehicle_parameters_20261028T091750.json')
        old=from_measurements(old_data,self.nav,'previous')
        for angles in [[0,0,0],[90,0,0],[180,0,0],[-90,0,0],[37,-6,9]]:
            rwc=Rotation.from_euler('ZYX',angles,degrees=True).as_matrix()
            rwi=rwc@mount_rotation(self.nav);imu=np.array([7.,-3.,2.])
            previous=world_geometry(imu,rwi,old)
            current=world_geometry(imu,rwi,self.vehicle)
            np.testing.assert_array_equal(previous['center_enu_m'],current['center_enu_m'])
            for name in ['left_track','right_track','header','cutting_line']:
                np.testing.assert_array_equal(previous['polygons_enu_m'][name],current['polygons_enu_m'][name])
            delta=np.asarray(current['polygons_enu_m']['body'])-previous['polygons_enu_m']['body']
            expected=np.array([[-.4,0,0],[0,0,0],[0,0,0],[-.4,0,0]])@rwc.T
            np.testing.assert_allclose(delta,expected,atol=1e-12)
    def test_wrong_frame_and_inconsistent_measurement_rejected(self):
        for key,value in [('body_width',3.),('track_gauge',3.),('cutting_width',3.5)]:
            data=copy.deepcopy(self.data);data['values'][key]=value
            with self.assertRaises(ValueError):from_measurements(data,self.nav,'test')
        data=copy.deepcopy(self.data);data['reference_frame']['id']='front_axle_ground_flu'
        with self.assertRaises(ValueError):from_measurements(data,self.nav,'test')
    def test_four_headings_rotating_about_fixed_antenna(self):
        antenna=np.array([10.,20.,2.8]);expected={0:[8.4,19.75,0.],90:[10.25,18.4,0.],180:[11.6,20.25,0.],-90:[9.75,21.6,0.]}
        for yaw,want in expected.items():
            rz=Rotation.from_euler('z',yaw,degrees=True).as_matrix();r=rz@mount_rotation(self.nav)
            imu=reference_from_antenna(antenna,r,self.nav['imu_to_left_antenna_m'],[0,0,0])
            s=reference_state(10**9,0,imu,Rotation.from_matrix(r).as_quat(),self.nav)
            np.testing.assert_allclose(s['points']['vehicle'],want,atol=1e-12)
            np.testing.assert_allclose(s['points']['cutter'],np.asarray(want)+rz@np.array([3.3,0,.2]),atol=1e-12)
            np.testing.assert_allclose(s['points']['antenna'],antenna,atol=1e-12)
    def test_full_roll_pitch_yaw_and_ground_footprint(self):
        c=np.array([4.,-8.,1.2]);rwc=Rotation.from_euler('ZYX',[37.,-6.,9.],degrees=True).as_matrix()
        rwi=rwc@mount_rotation(self.nav);imu=c+rwc@np.array([1.6,-.35,2.9])
        s=reference_state(1,0,imu,Rotation.from_matrix(rwi).as_quat(),self.nav)
        np.testing.assert_allclose(s['points']['vehicle'],c,atol=1e-12)
        for key,poly in self.vehicle['polygons_C_m'].items():
            np.testing.assert_allclose(s['vehicle_geometry']['polygons_enu_m'][key],np.asarray(poly)@rwc.T+c,atol=1e-12)
    def test_angular_velocity_reference_offset(self):
        r=Rotation.from_euler('ZYX',[60,5,-7],degrees=True).as_matrix();w=np.array([.05,-.1,.4]);lever=np.array(self.nav['imu_to_track_contact_midpoint_m']);vi=np.array([.7,-.2,.01]);dt=1e-7
        finite_difference=vi+(r@Rotation.from_rotvec(w*dt).as_matrix()@lever-r@lever)/dt
        np.testing.assert_allclose(reference_velocity(vi,r,w,lever),finite_difference,atol=1e-7)
    def test_map_points_stay_in_imu_reference_no_double_offset(self):
        q=Rotation.from_euler('ZYX',[30,13,0],degrees=True).as_quat()
        rows=[(t,0,np.array([4.,5.,6.]),q) for t in [10**9,1020000000]]
        points=np.array([[5.,0.,-1.,.4],[8.,1.,-2.,.8]],np.float32);times=np.array([1005000000,1015000000],np.int64)
        stripped=copy.deepcopy(self.nav)
        for key in ['vehicle_geometry','imu_to_track_contact_midpoint_m','imu_to_cutter_m']:stripped.pop(key)
        a=fused_transform(SimpleNamespace(poses=rows,cfg=self.nav),points,times)
        b=fused_transform(SimpleNamespace(poses=rows,cfg=stripped),points,times)
        for aa,bb in zip(a,b):np.testing.assert_array_equal(aa,bb)
    def test_reference_sampling_rejects_real_gap_and_extrapolation(self):
        b=ReferenceBuffer(self.nav);q=Rotation.from_euler('y',13,degrees=True).as_quat()
        b.add([(10**9,0,[1,2,3],q),(1020000000,1,[1,2,3],q)])
        self.assertIsNone(b.at(1010000000)[0]);self.assertIsNone(b.at(1030000000)[0])
    def test_mapping_and_default_model_contracts_unchanged(self):
        old=read(Path(read(ROOT/'evidence/base_snapshot.json')['base'])/'config/run.json')
        nominal = WS / 'src/autohar_lidar_camera_preview/config/nominal_8mm_1624x1240.yaml'
        projection = yaml.safe_load(nominal.read_text())['/**']['ros__parameters']
        self.assertEqual(projection, self.cfg['projection'])
        for key in ['semantic_update','model_id']:
            self.assertEqual(old[key],self.cfg[key])
        for key in ['self_filter','geodetic_origin','pose_quality','imu_clock_shift_s','gnss_heading_offset_deg']:
            self.assertEqual(old['navigation'][key],self.nav[key])
    def test_isolated_endpoint_configuration(self):
        endpoints=read(ROOT/'config/replay_endpoint.json')
        self.assertEqual(self.cfg['domain_id'],endpoints['domain_id'])
        self.assertEqual(self.cfg['viewer_port'],endpoints['viewer_port'])
        self.assertNotEqual(self.cfg['domain_id'],111)
        self.assertNotEqual(self.cfg['viewer_port'],8811)

    def test_real_publisher_mapper_viewer_methods(self):
        from navigation_node import NavigationProvider
        from native_node import LiveMap
        from viewer_node import Viewer
        from std_msgs.msg import String
        from pose_quality import SCHEMA
        q=Rotation.from_euler('y',13,degrees=True).as_quat();t=self.cfg['start_ns']+10**9
        rows=[(t+i*20000000,0,np.array([10.,20.,3.]),q) for i in range(3)]
        quality=OrderedDict((x,dict(schema=SCHEMA,stamp_ns=x,chain=0,map_eligible=True,reason='ready')) for x,*_ in rows)
        published=[];core=SimpleNamespace(poses=deque(rows),last_event_ns=rows[-1][0],counts={},pose_quality=quality,unsupported_intervals=[],stream_status=lambda:dict(map_eligible=True,reason='ready'))
        core.cfg,core.origin_ready=self.nav,True
        provider=SimpleNamespace(core=core,cfg=self.cfg,last_publish_wall=0,last_input_wall=time.monotonic(),received={},last_emitted=-1,context=SimpleNamespace(ok=lambda:True),publisher=SimpleNamespace(publish=lambda m:published.append(m)))
        provider.performance=Counter()
        NavigationProvider.publish_new(provider,force=True);self.assertEqual(len(published),1)
        msg=published[0];data=json.loads(msg.data)
        self.assertEqual(data['position_reference'],'imu_origin');self.assertIn('vehicle',data['reference_points']['points'])
        receiver=SimpleNamespace(navcfg=self.nav,nav=SimpleNamespace(poses=deque(),counts={}),nav_lock=threading.Lock(),condition=threading.Condition())
        receiver.inputs_changed=receiver.condition.notify_all
        LiveMap.receive_poses(receiver,msg)
        np.testing.assert_array_equal(receiver.nav.poses[-1][2],rows[-1][2])
        viewer=SimpleNamespace(cfg=self.cfg,lock=threading.Lock(),references=ReferenceBuffer(self.nav),map_stamp=t+10000000,maps=[{},{}],batches=deque(),seq=0,pose=None,seg={},mapping={},latest_quality=None,saved_map_reference=None)
        Viewer.receive_pose(viewer,msg);state=Viewer.state(viewer,-1,1)
        self.assertEqual(state['default_reference'],'vehicle');self.assertEqual(state['map_reference']['stamp_ns'],t+10000000)
        self.assertEqual(state['latest_reference']['stamp_ns'],t+40000000)
        self.assertIn('vehicle_geometry',state['map_reference'])
        write(ROOT/'evidence/viewer_fixture.json',state)

if __name__=='__main__':unittest.main(verbosity=2)
