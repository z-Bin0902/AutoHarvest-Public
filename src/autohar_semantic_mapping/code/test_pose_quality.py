from bindings import *
import copy,tempfile,unittest
from collections import deque
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from navigation_v4 import NavigationMap
from navigation_v3 import NavigationMap as Before
from pose_quality import SCHEMA,require_mapping_support,receive_quality,quality_payload
from pkg_harvester_localization.harvest_geometry import PoseSupportError

class PoseQualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.cfg=read(ROOT/'config/run.json')['navigation'];self.number=0
        self.r=Rotation.from_euler('y',13,degrees=True)
    def nav(self,cls=NavigationMap):
        self.number+=1;n=cls(copy.deepcopy(self.cfg),'fused',Path(self.tmp.name)/str(self.number),10**9)
        self.addCleanup(n.close);return n
    def imu(self,t):
        return dict(t=t,kind=0,arrival=t+300000000,q=self.r.as_quat().tolist(),
                    x=[0.,0.,0.,*self.r.inv().apply([0.,0.,9.81])],raw_stamp=t+3000000)
    def gnss(self,t,offset=0.,heading=180.):
        g=self.cfg['geodetic_origin']
        return dict(t=t,kind=1,arrival=t+300000000,nav=dict(source_time_valid=True,position_type=4,
            satellites_used=20,heading_flag_raw=4,heading_deg=heading,latitude_deg=g[0]+offset/111000.,
            longitude_deg=g[1],ellipsoid_height_m=g[2],velocity_enu_mps=[0.,0.,0.],
            ecef_std_m=[.03,.03,.05],velocity_std_mps=[.02,.02,.03],stamp_ns=t))
    def feed(self,n,start=1000000000,end=2400000000,gnss=True,offset=0.):
        for t in range(start,end+1,2000000):
            ev=[self.imu(t)]
            if gnss and (t-1000000000)%200000000==0:ev.append(self.gnss(t,offset))
            n.now=t+300000000;n.process(t,ev)
    def test_no_gap_filter_equivalence(self):
        a=self.nav(Before);b=self.nav();self.feed(a);self.feed(b)
        for key in ['p','v','r','P','ba','bg']:np.testing.assert_allclose(getattr(a.ek,key),getattr(b.ek,key),rtol=1e-12,atol=1e-12)
        self.assertTrue(b.quality_at_state()['map_eligible'])
    def test_six_ms_preserves_state_and_bias_not_mapping_support(self):
        n=self.nav();self.feed(n);original=n.ek;n.ek.ba[:]=[.01,-.02,.03]
        n.process(2406000000,[self.imu(2406000000)])
        self.assertIs(n.ek,original);np.testing.assert_array_equal(n.ek.ba,[.01,-.02,.03])
        self.assertEqual(n.counts['initializations'],1);self.assertEqual(n.counts['short_imu_gaps'],1)
        self.assertFalse(n.quality_at_state()['map_eligible'])
        self.feed(n,2408000000,3000000000)
        self.assertTrue(n.quality_at_state()['map_eligible'])
        with self.assertRaisesRegex(PoseSupportError,'unsupported IMU'):
            require_mapping_support(list(n.poses),n.pose_quality,n.unsupported_intervals,2402000000,2404000000)
    def test_long_gap_has_no_integration_or_interpolated_poses(self):
        n=self.nav();self.feed(n);old=n.ek
        n.process(3400000000,[self.imu(3400000000),self.gnss(3400000000)])
        self.assertIsNone(n.ek);self.assertEqual(n.chain,1)
        self.assertFalse(any(2400000000<t<3400000000 for t,*_ in n.poses))
        self.feed(n,3402000000,4400000000)
        self.assertIsNot(n.ek,old);self.assertEqual(n.counts['long_imu_gaps'],1)
        self.assertEqual(n.counts['rejoin_checks'],1);self.assertTrue(n.join_ok)
        self.assertTrue(n.quality_at_state()['map_eligible'])
        recovering=[q for q in n.pose_quality.values() if q['chain']==1 and q['stamp_ns']<4400000000]
        self.assertTrue(any(not q['map_eligible'] for q in recovering))
    def test_implausible_rejoin_stays_blocked(self):
        n=self.nav();self.feed(n)
        n.process(3400000000,[self.imu(3400000000)])
        self.feed(n,3402000000,5000000000,offset=10.)
        self.assertFalse(n.join_ok);self.assertEqual(n.counts['rejoin_refused'],1)
        self.assertEqual(n.quality_at_state()['reason'],'rejoin_refused_new_map_required')
    def test_stale_gnss_and_heading_covariance_gate(self):
        n=self.nav();self.feed(n);self.feed(n,2402000000,2900000000,gnss=False)
        self.assertEqual(n.quality_at_state()['reason'],'stale_gnss')
        n.last_position_fix=n.state_time
        self.assertEqual(n.quality_at_state()['reason'],'stale_heading')
        n.last_heading_fix=n.state_time;n.ek.P[:3,:3]=np.eye(3)
        self.assertEqual(n.quality_at_state()['reason'],'covariance_exceeds_limit')
    def test_rejected_heading_stops_mapping(self):
        n=self.nav();self.feed(n)
        self.feed(n,2402000000,2598000000,gnss=False)
        n.process(2600000000,[self.imu(2600000000),self.gnss(2600000000,heading=90.)])
        self.assertGreater(n.counts['heading_rejected'],0);self.assertFalse(n.quality_at_state()['map_eligible'])
    def test_point_support_and_contract_missing_fail_closed(self):
        poses=[(t,0,np.zeros(3),np.array([0.,0.,0.,1.])) for t in [100,120,140]]
        q={t:dict(schema=SCHEMA,stamp_ns=t,chain=0,map_eligible=True,reason='ready') for t,*_ in poses}
        q[100]['map_eligible']=False;q[100]['reason']='recovering'
        self.assertTrue(require_mapping_support(poses,q,[],120,130)['accepted'])
        with self.assertRaises(PoseSupportError):require_mapping_support(poses,q,[],110,130)
        with self.assertRaises(PoseSupportError):require_mapping_support(poses,{},[],120,130)
        with self.assertRaises(ValueError):receive_quality(SimpleNamespace(poses=deque(poses)),{})
    def test_quality_serialization_closes_open_gap(self):
        n=self.nav();self.feed(n)
        n.process(2406000000,[self.gnss(2406000000)])
        receiver=SimpleNamespace(poses=deque(n.poses))
        receive_quality(receiver,json.loads(json.dumps(quality_payload(n,0))))
        self.assertIsNone(receiver.unsupported_intervals[-1]['end_ns'])
        n.process(2408000000,[self.imu(2408000000)])
        receive_quality(receiver,json.loads(json.dumps(quality_payload(n,0))))
        self.assertEqual(receiver.unsupported_intervals[-1]['end_ns'],2408000000)
    def test_future_gnss_does_not_make_past_pose_healthy(self):
        n=self.nav();self.feed(n)
        n.process(2406000000,[self.imu(2406000000),self.gnss(2406000000)])
        old=json.dumps(n.pose_quality[2406000000],sort_keys=True)
        self.feed(n,2408000000,3000000000)
        self.assertEqual(old,json.dumps(n.pose_quality[2406000000],sort_keys=True))
        self.assertFalse(n.pose_quality[2406000000]['map_eligible'])

    # continuity=gnss_priority (live vehicle, 2026-11-03): GNSS keeps the pose going without the IMU.
    def priority(self,mapping=True):
        cfg=copy.deepcopy(self.cfg)
        cfg['pose_quality']=dict(cfg.get('pose_quality',{}),continuity='gnss_priority',gnss_only_map_eligible=mapping)
        self.number+=1;n=NavigationMap(cfg,'fused',Path(self.tmp.name)/str(self.number),10**9)
        self.addCleanup(n.close);return n
    def stamped(self,t):
        sec,ns=divmod(t,10**9);return SimpleNamespace(stamp=SimpleNamespace(sec=sec,nanosec=ns))
    def gnss_msg(self,t):
        g=self.cfg['geodetic_origin']
        return SimpleNamespace(header=self.stamped(t),source_time_valid=True,position_type=4,heading_flag_raw=4,
            satellites_used=20,heading_deg=180.,latitude_deg=g[0],longitude_deg=g[1],ellipsoid_height_m=g[2],
            velocity_east_mps=0.,velocity_north_mps=0.,velocity_up_mps=0.,velocity_east_std_mps=.02,
            velocity_north_std_mps=.02,velocity_up_std_mps=.03,ecef_x_std_m=.01,ecef_y_std_m=.01,ecef_z_std_m=.02,
            hdop=.8,pdop=1.2)
    def imu_msg(self,t):
        q=self.r.as_quat();a=self.r.inv().apply([0.,0.,9.81]);v=lambda x,y,z:SimpleNamespace(x=x,y=y,z=z)
        return SimpleNamespace(header=self.stamped(t),orientation=SimpleNamespace(x=q[0],y=q[1],z=q[2],w=q[3]),
            angular_velocity=v(0.,0.,0.),linear_acceleration=v(*a),orientation_covariance=[0.]*9)
    def test_priority_without_any_imu_gives_continuous_gnss_only_poses(self):
        n=self.priority()
        for t in range(1000000000,3000000001,200000000):
            n.now=t+300000000;n.process(t,[self.gnss(t)])
        self.assertIsNone(n.ek);self.assertEqual(n.chain,0)
        times=[p[0] for p in n.poses];self.assertGreater(len(times),35)
        self.assertLessEqual(max(np.diff(times)),50000000)
        status=n.stream_status();self.assertTrue(status['map_eligible']);self.assertEqual(status['reason'],'ready_gnss_only')
        forward=Rotation.from_quat(n.poses[-1][3]).apply(n.p['vehicle_forward_in_imu'])
        np.testing.assert_allclose(forward,[1.,0.,0.],atol=1e-9)  # heading 180 -> vehicle ENU yaw 0 (east)
        self.assertTrue(require_mapping_support(list(n.poses),n.pose_quality,n.unsupported_intervals,
                                                2100000000,2300000000)['accepted'])
        self.assertFalse(self.priority(mapping=False).policy['gnss_only_map_eligible'])
    def test_priority_long_gap_keeps_chain_and_bridges_with_gnss(self):
        n=self.priority();self.feed(n,end=2420000000)
        # The fifth startup fix ends GNSS-only at 2.4 s; the next output is
        # the first admitted fused pose and supplies the rejoin anchor.
        self.assertIsNotNone(n.last_good_anchor)
        self.assertEqual(n.pose_quality[2420000000]['mode'],'fused')
        for t in range(2600000000,3400000001,200000000):
            n.now=t+300000000;n.process(t,[self.gnss(t)])
        self.assertIsNone(n.ek);self.assertEqual(n.chain,0)
        bridge=[p[0] for p in n.poses if 2600000000<=p[0]<=3400000000]
        self.assertLessEqual(max(np.diff(bridge)),50000000)
        self.assertIsNotNone(n.unsupported_intervals[-1]['end_ns'])  # loss closed where GNSS took over
        self.assertTrue(require_mapping_support(list(n.poses),n.pose_quality,n.unsupported_intervals,
                                                2900000000,3100000000)['accepted'])
        self.feed(n,3402000000,4400000000)
        self.assertIsNotNone(n.ek);self.assertEqual(n.chain,0);self.assertTrue(n.join_ok)
        self.assertTrue(n.join_result['accepted']);self.assertEqual(n.counts['rejoin_refused'],0)
        self.assertTrue(n.quality_at_state()['map_eligible'])
    def test_priority_inconsistent_rejoin_stays_blocked_after_good_fixes(self):
        n=self.priority();self.feed(n,end=2420000000)
        trusted=n.last_admitted[0]
        n.process(3400000000,[self.imu(3400000000)])
        self.feed(n,3402000000,5000000000,offset=10.)
        self.assertFalse(n.join_ok);self.assertFalse(n.join_result['continuity_ok'])
        self.assertGreaterEqual(n.good_fixes,n.policy['gnss_rejoin_good_fixes'])
        self.assertEqual(n.last_admitted[0],trusted)
        for q in (n.quality_at_state(),n.stream_status()):
            self.assertEqual(q['reason'],'rejoin_refused_new_map_required')
            self.assertFalse(q['map_eligible']);self.assertFalse(q['drive_eligible'])
        with self.assertRaises(PoseSupportError):
            require_mapping_support(list(n.poses),n.pose_quality,n.unsupported_intervals,
                                    4600000000,4800000000)
    def test_priority_stalled_imu_does_not_hold_gnss_and_late_imu_is_dropped(self):
        n=self.priority()
        for t in range(1000000000,3000000001,200000000):n.push('gnss',self.gnss_msg(t),t+300000000)
        self.assertGreater(n.counts['gnss_only_poses'],0);self.assertGreater(n.counts['imu_stalled_advances'],0)
        n.push('imu',self.imu_msg(1500000000),3300000000)  # GNSS already moved the stream past it
        self.assertEqual(n.counts['late_imu_dropped'],1)
        strict=self.nav()
        for t in range(1000000000,3000000001,200000000):strict.push('gnss',self.gnss_msg(t),t+300000000)
        self.assertEqual(len(strict.poses),0)  # strict waits for the IMU frontier, as before
    def bridged(self,seconds=3.):
        n=self.priority();n.policy['imu_bridge_max_s']=seconds;return n
    def test_priority_short_gnss_loss_is_bridged_by_imu_for_driving_only(self):
        n=self.bridged();self.feed(n)
        self.feed(n,2402000000,3400000000,gnss=False)  # 1 s without GNSS
        q=n.quality_at_state()
        self.assertFalse(q['map_eligible']);self.assertTrue(q['drive_eligible']);self.assertEqual(q['mode'],'imu_bridge')
        self.feed(n,3402000000,4200000000)  # Recovery within the independent output-rejoin window.
        q=n.quality_at_state();self.assertTrue(q['map_eligible']);self.assertEqual(q['mode'],'fused')
        self.assertTrue(n.join_ok);self.assertEqual(n.counts['rejoin_refused'],0)
        strict=self.nav();self.feed(strict);self.feed(strict,2402000000,3400000000,gnss=False)
        self.assertFalse(strict.quality_at_state()['drive_eligible'])
    def test_priority_expired_gnss_bridge_cannot_bypass_rejoin_deadline(self):
        n=self.bridged();self.feed(n)
        self.feed(n,2402000000,5600000000,gnss=False)  # 3.2 s without GNSS exceeds the drive bridge.
        q=n.quality_at_state()
        self.assertFalse(q['map_eligible']);self.assertFalse(q['drive_eligible'])
        trusted=n.last_admitted[0]
        self.assertGreater((5800000000-trusted)*1e-9,n.policy['max_rejoin_elapsed_s'])
        self.feed(n,5602000000,6400000000)  # Returning fixed GNSS must not release the latch.
        self.assertFalse(n.join_ok);self.assertEqual(n.last_admitted[0],trusted)
        self.assertGreaterEqual(n.good_fixes,n.policy['gnss_rejoin_good_fixes'])
        for q in (n.quality_at_state(),n.stream_status()):
            self.assertEqual(q['reason'],'rejoin_refused_new_map_required')
            self.assertFalse(q['map_eligible']);self.assertFalse(q['drive_eligible'])
    def test_priority_gnss_stall_does_not_hold_imu_propagation(self):
        def run(n):
            for t in range(1000000000,3400000001,2000000):
                n.push('imu',self.imu_msg(t),t+10000000)
                if t<=2400000000 and (t-1000000000)%200000000==0:n.push('gnss',self.gnss_msg(t),t+10000000)
            return max([p[0] for p in n.poses],default=0)
        self.assertGreater(run(self.bridged()),2800000000)   # IMU advances, retaining the 0.5 s GNSS recovery window
        self.assertLess(run(self.nav()),2500000000)          # strict: waits for the next GNSS fix


    def test_priority_imu_recovery_keeps_published_quality_ready(self):
        n = self.priority()
        self.feed(n)
        for t in range(2600000000, 3400000001, 200000000):
            n.now = t + 300000000
            n.process(t, [self.gnss(t)])
        self.assertEqual(n.stream_status()['mode'], 'gnss_only')
        modes = set()
        for t in range(3402000000, 4820000001, 2000000):
            events = [self.imu(t)]
            if (t - 1000000000) % 200000000 == 0:
                events.append(self.gnss(t))
            n.now = t + 300000000
            n.process(t, events)
            status = n.stream_status()
            self.assertTrue(status['drive_eligible'], (t, status))
            self.assertTrue(status['map_eligible'], (t, status))
            if n.good_fixes < n.policy['gnss_rejoin_good_fixes']:
                self.assertEqual(status['mode'], 'gnss_only')
            else:
                self.assertEqual(status['mode'], 'fused')
            modes.add(status['mode'])
        self.assertEqual(modes, {'gnss_only', 'fused'})
        self.assertIsNone(n.gnss_only)
        stamps = [p[0] for p in n.poses if p[0] >= 3400000000]
        self.assertTrue(np.all(np.diff(stamps) > 0))
        self.assertLessEqual(max(np.diff(stamps)), 50000000)
        self.assertTrue(require_mapping_support(
            list(n.poses), n.pose_quality, n.unsupported_intervals,
            3350000000, 4820000000)['accepted'])

    def test_priority_second_imu_loss_during_warmup_keeps_gnss_support(self):
        n = self.priority()
        self.feed(n)
        for t in range(2600000000, 3400000001, 200000000):
            n.now = t + 300000000
            n.process(t, [self.gnss(t)])
        self.feed(n, 3402000000, 4000000000)
        self.assertIsNotNone(n.ek)
        self.assertEqual(n.stream_status()['mode'], 'gnss_only')
        # The newly initialized filter loses its IMU before it is qualified.
        n.now = 4500000000
        n.process(4200000000, [self.gnss(4200000000)])
        self.assertIsNone(n.ek)
        self.assertTrue(n.stream_status()['drive_eligible'])
        self.assertTrue(require_mapping_support(
            list(n.poses), n.pose_quality, n.unsupported_intervals,
            3950000000, 4150000000)['accepted'])

    def test_priority_delayed_gnss_can_start_and_recover(self):
        for initial_delay in (100000000, 300000000):
            with self.subTest(initial_delay_ns=initial_delay):
                n = self.bridged()
                events = []
                for t in range(1000000000, 7500000001, 2000000):
                    events.append((t + 10000000, 'imu', self.imu_msg(t)))
                    if (t - 1000000000) % 200000000 == 0 and t <= 6800000000:
                        if t <= 2400000000 or t >= 4400000000:
                            delay = initial_delay if t <= 2400000000 else 300000000
                            events.append((t + delay, 'gnss', self.gnss_msg(t)))
                for receipt, kind, msg in sorted(events, key=lambda event: event[0]):
                    n.push(kind, msg, receipt)
                self.assertEqual(n.counts['late_gnss'], 0)
                self.assertEqual(n.gnss_frontier, 6800000000)
                self.assertGreaterEqual(n.last_position_fix, 6600000000)
                self.assertEqual(n.stream_status()['reason'], 'ready')
                self.assertTrue(n.stream_status()['drive_eligible'])
                self.assertEqual(n.hold, round(n.cfg['reorder_buffer_s'] * 1e9))

    def test_bridge_deadline_does_not_slide_with_imu_updates(self):
        n = self.bridged()
        self.feed(n)
        for end in (3400000000, 4400000000):
            start = 2402000000 if end == 3400000000 else 3402000000
            self.feed(n, start, end, gnss=False)
            status = n.quality_at_state()
            self.assertEqual(status['mode'], 'imu_bridge')
            self.assertEqual(status['gnss_fix_stamp_ns'], 2400000000)
            self.assertEqual(status['imu_bridge_until_ns'], 5400000000)

if __name__=='__main__':unittest.main(verbosity=2)
