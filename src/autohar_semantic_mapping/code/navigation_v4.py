"""Isolated GNSS-priority ESKF with bounded drop tolerance and map admission.

No measurements are fabricated. A <=20 ms IMU loss may use bounded held-input
prediction to preserve biases, but the entire loss is forbidden to the mapper.
Long losses stop propagation, initialize a new chain, and require a continuity
check and consecutive real GNSS fixes before mapping resumes.

pose_quality.continuity='gnss_priority' (live vehicle, 2026-11-03) keeps the pose
going without the IMU instead: GNSS is the primary source and the IMU refines it.
A stalled IMU stream no longer holds back GNSS processing, late IMU samples are
dropped instead of stopping the node, and while the filter has no IMU the pose
comes from the RTK fix and the dual-antenna heading (tilt held from the last
fused pose, else level), on the same chain. The filter-reinitialization check
logs continuity in this mode; the separate published-output continuity gate
still latches implausible or expired rejoins. Fused handover also requires
consecutive good fixes and agreement with the supported GNSS pose.
'strict' (default) keeps the behaviour above.
"""
import json
from collections import OrderedDict, deque
import numpy as np
from scipy.signal import sosfilt_zi
from scipy.spatial.transform import Rotation, Slerp
from navigation_v3 import NavigationMap as Parent
from rigid_reference import initialized, reference_from_antenna
from heading_filter import gnss_covariance
from navigation_acceleration import HeadingESKF, filter_one
from pkg_harvester_localization.harvest_geometry import enu_positions
from pkg_harvester_localization.harvest_map import mount_rotation
from pose_quality import DEFAULTS, SCHEMA

def wrap(x):return float(np.arctan2(np.sin(x),np.cos(x)))

class NavigationMap(Parent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.policy={**DEFAULTS,**self.cfg.get('pose_quality',{})}
        if self.policy['short_imu_gap_max_s']<self.gap/1e9 or self.policy['short_imu_gap_max_s']>.020:
            raise ValueError('Bounded missing-input prediction must be between strict IMU limit and 20 ms')
        self.pose_quality=OrderedDict();self.unsupported_intervals=deque()
        self.quality_file=(self.out/'pose_quality.jsonl').open('w')
        self.active_gap=None;self.long_gap_reset=False;self.raw_last_imu=None
        self.last_gap_end=None;self.good_fixes=0;self.required_fixes=self.policy['initial_good_fixes']
        self.last_position_fix=None;self.last_heading_fix=None;self.last_update_good=False
        self.last_good_anchor=None;self.rejoin_anchor=None;self.join_ok=True;self.join_result=None
        self.last_event_ns=None
        self.recovery_reason='initializing';self.missing_inflated_until=None
        self.counts.update(short_imu_gaps=0,long_imu_gaps=0,short_gap_predictions=0,
            recovery_events=0,rejoin_checks=0,rejoin_refused=0,map_eligible_poses=0,
            map_blocked_poses=0,large_correction_blocks=0)
        if self.policy['continuity'] not in ('strict','gnss_priority'):
            raise ValueError('pose_quality.continuity must be strict or gnss_priority')
        self.gnss_priority=self.policy['continuity']=='gnss_priority'
        if self.gnss_priority and not (0<self.policy['gnss_only_output_s']<=.1 and
                self.policy['gnss_only_bridge_max_s']>=self.policy['gnss_only_output_s'] and self.policy['imu_stall_s']>0):
            raise ValueError('gnss_priority needs 0 < gnss_only_output_s <= 0.1 s <= bridge and imu_stall_s > 0')
        self.gnss_only=None;self.last_tilt=None;self.mount=mount_rotation(self.cfg)
        self.raw_anchor=None;self.raw_good=0;self.fallback_ok=False
        self.differenced_velocity=None
        self.last_admitted=None
        self.center_lever=np.asarray(self.cfg.get('imu_to_track_contact_midpoint_m',[0.,0.,0.]))
        self.forward=self.mount.T @ np.array([1.,0.,0.])
        self.counts.update(gnss_only_poses=0,gnss_only_intervals=0,late_imu_dropped=0,imu_stalled_advances=0,
                           gnss_stalled_advances=0)

    def push(self,topic,msg,receipt_ns):
        if self.gnss_priority and topic=='imu':
            t=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)+round(self.cfg['imu_clock_shift_s']*1e9)
            if t<=self.committed:
                # GNSS already moved the stream past this sample (stalled or backlogged IMU): a gap, not a stop.
                self.counts['late_imu_dropped']+=1
                self.now=max(self.now,int(receipt_ns));self.advance(self.now);return
        super().push(topic,msg,receipt_ns)

    def advance(self,now,final=False):
        latest=max(self.now,int(now))
        if (self.gnss_priority and not final and
                self.imu_frontier<latest-round(self.policy['imu_stall_s']*1e9)):
            # A stalled or absent IMU stream must not hold GNSS back: commit on the GNSS frontier alone.
            saved,self.imu_frontier=self.imu_frontier,2**62
            self.counts['imu_stalled_advances']+=1
            try:return super().advance(now,final)
            finally:self.imu_frontier=saved
        if (self.gnss_priority and not final and self.policy['imu_bridge_max_s']>0 and
                self.gnss_frontier<latest-round(self.policy['gnss_stall_s']*1e9)):
            # Keep enough uncommitted IMU history for a returning GNSS fix within the
            # configured delivery budget. Otherwise every recovered fix can be late.
            saved_frontier, saved_hold = self.gnss_frontier, self.hold
            self.gnss_frontier = 2**62
            self.hold = max(self.hold, round(self.policy['gnss_stall_s'] * 1e9))
            self.counts['gnss_stalled_advances'] += 1
            try:
                return super().advance(now, final)
            finally:
                self.gnss_frontier, self.hold = saved_frontier, saved_hold
        return super().advance(now,final)

    def reset_gap(self,t):
        chain=self.chain;super().reset_gap(t)
        # gnss_priority: every chain is anchored by the same RTK origin, so consumers keep one chain.
        if self.gnss_priority:self.chain=chain

    def _restart_imu_warmup(self):
        """gnss_priority with no filter running: an IMU gap only restarts the warm-up (nothing to protect)."""
        self.zi=None;self.filtered=None;self.latest=None;self.last_imu=None;self.first_imu=None

    def _output_reference(self,t,p,r):
        forward=r @ self.forward
        return int(t), p + r @ self.center_lever, np.arctan2(forward[1],forward[0])

    def _check_output_join(self,reference,wait_for_fix=False):
        if not self.gnss_priority or not self.join_ok or self.last_admitted is None:
            return self.join_ok
        t,center,yaw=reference
        old_t,old_center,old_yaw=self.last_admitted
        dt=(t-old_t)*1e-9
        distance=float(np.linalg.norm(center-old_center))
        turn=abs(float(np.degrees(wrap(yaw-old_yaw))))
        max_move=self.policy['max_single_position_correction_m']+self.policy['gnss_fallback_speed_bound_mps']*dt
        max_turn=self.policy['rejoin_yaw_base_deg']+self.policy['rejoin_yaw_rate_limit_deg_s']*dt
        if 0<=dt<=self.policy['max_rejoin_elapsed_s'] and distance<=max_move and turn<=max_turn:
            return True
        if (wait_for_fix and 0<=dt<=self.policy['gnss_max_age_s'] and turn<=max_turn
                and distance<=max_move+self.policy['max_single_position_correction_m']):
            return False
        self.join_ok=False
        self.counts['rejoin_refused']+=1
        self.log('output_discontinuity',stamp_ns=t,last_trusted_ns=old_t,elapsed_s=dt,
                 center_displacement_m=distance,max_displacement_m=max_move,yaw_change_deg=turn,max_yaw_change_deg=max_turn)
        return False

    def _gnss_only(self,t,n):
        """No IMU in the filter: pose from the RTK fix and the dual-antenna heading (gnss_priority)."""
        yaw=np.pi-np.deg2rad(n['heading_deg'])  # same convention as HeadingESKF.update_heading
        pitch,roll=(0.,0.) if self.last_tilt is None else self.last_tilt
        r=Rotation.from_euler('ZYX',[yaw,pitch,roll]).as_matrix()@self.mount
        p=reference_from_antenna(n['position_enu_m'],r,self.p['lever_arm_imu_to_left_antenna_m'],np.zeros(3))
        velocity_valid=n['velocity_valid']
        v=np.asarray(n['velocity_enu_mps'],float) if velocity_valid else self.differenced_velocity
        if v is None:return
        q=Rotation.from_matrix(r).as_quat()
        supported=not self.policy['gnss_fallback_on_rejection'] or self.fallback_ok
        reference=self._output_reference(t,p,r)
        continuous=not supported or self._check_output_join(reference,wait_for_fix=True)
        info=dict(position_std_m=[float(x) for x in n.get('ecef_std_m',[np.nan]*3)],
                  yaw_std_deg=float(self.p['heading']['std_deg']),tilt='held_from_last_fused_pose' if self.last_tilt is not None else 'level')
        info.update(continuous=continuous,velocity_valid=bool(velocity_valid),velocity_source='receiver' if velocity_valid else 'position_difference')
        previous=self.gnss_only
        if previous is None:
            if self.active_gap is not None:
                # From here the interval is supported by GNSS alone, so the IMU loss ends for mapping.
                self.active_gap['end_ns']=int(t)
                self.log('imu_loss_interval',**self.active_gap,duration_s=(t-self.active_gap['start_ns'])*1e-9,
                         treatment='gnss_only_after_reset',state_preserved=False)
                self.counts['long_imu_gaps']+=1;self.last_gap_end=t;self.active_gap=None;self.long_gap_reset=False
            self.counts['gnss_only_intervals']+=1;self.log('gnss_only_start',stamp_ns=int(t),chain=self.chain,**info)
        elif self.join_ok and continuous and supported and previous['supported'] and 0<t-previous['t']<=self.policy['gnss_only_bridge_max_s']*1e9:
            # Fill between fixes so consumers keep the same <=110 ms pose spacing as the fused output.
            times=np.arange(previous['t']+round(self.policy['gnss_only_output_s']*1e9),t,
                            round(self.policy['gnss_only_output_s']*1e9),dtype=np.int64)
            if len(times):
                rotations=Slerp([previous['t'],t],Rotation.from_quat([previous['q'],q]))(times).as_quat()
                for ti,qi in zip(times,rotations):
                    w=(ti-previous['t'])/(t-previous['t'])
                    self._emit_gnss_only(int(ti),(1-w)*previous['p']+w*p,qi,(1-w)*previous['v']+w*v,
                                         dict(info,velocity_valid=bool(velocity_valid and previous['velocity_valid'])))
        self._emit_gnss_only(int(t),p,q,v,info)
        self.gnss_only=dict(t=int(t),p=p,q=q,v=v,supported=supported and continuous and self.join_ok,velocity_valid=velocity_valid)
        if self.pose_quality[t]['map_eligible']:self.last_admitted=reference

    def _emit_gnss_only(self,t,p,q,v,info):
        p=np.asarray(p,float);q=np.asarray(q,float);v=np.asarray(v,float)
        self.poses.append((t,self.chain,p.copy(),q))
        self.tw.writerow([t,self.chain,self.now,self.max_dependency,*p,*v,*q,*np.zeros(6)])
        self.counts['pose_outputs']+=1;self.counts['gnss_only_poses']+=1
        self.latest_pose=(t,p.copy(),q,v.copy())
        self.last_output = t
        support=not self.policy['gnss_fallback_on_rejection'] or self.fallback_ok
        support=support and self.join_ok and info['continuous']
        eligible=bool(self.policy['gnss_only_map_eligible'] and support)
        quality=dict(schema=SCHEMA,stamp_ns=t,chain=int(self.chain),map_eligible=eligible,
            reason='rejoin_refused_new_map_required' if not self.join_ok else ('waiting_for_consistent_handover' if not info['continuous'] else ('ready_gnss_only' if eligible else 'gnss_only_mapping_disabled')),
            position_std_m=info['position_std_m'],rotation_std_deg=None,yaw_std_deg=info['yaw_std_deg'],
            gnss_age_s=0.,heading_age_s=0.,consecutive_good_fixes=self.good_fixes,
            required_good_fixes=self.required_fixes,join_ok=self.join_ok,mode='gnss_only',tilt=info['tilt'],
            velocity_valid=info['velocity_valid'],velocity_source=info['velocity_source'],drive_eligible=bool(support and info['velocity_valid']),
            covariance_kind='GNSS only (no IMU in filter): RTK position, dual-antenna heading')
        self.pose_quality[t]=quality;self.quality_file.write(json.dumps(quality,separators=(',',':'))+'\n')
        self.counts['map_eligible_poses' if eligible else 'map_blocked_poses']+=1
        while self.pose_quality and next(iter(self.pose_quality))<t-11_000_000_000:self.pose_quality.popitem(last=False)

    def _degrade(self,reason):
        if self.good_fixes>=self.required_fixes:self.counts['recovery_events']+=1
        self.good_fixes=0;self.required_fixes=self.policy['recovery_good_fixes']
        self.recovery_reason=reason;self.last_update_good=False

    def _begin_gap(self):
        self.active_gap=dict(start_ns=int(self.last_imu),end_ns=None)
        self.unsupported_intervals.append(self.active_gap)
        self.missing_inflated_until=self.last_imu
        self._degrade('recovering_after_imu_loss')

    def _long_gap(self,t):
        if self.long_gap_reset:return
        self.rejoin_anchor=self.last_good_anchor
        # Emit, if needed, with degraded quality BEFORE destroying the filter.
        self.reset_gap(t)
        self.long_gap_reset=True;self.good_fixes=0
        self.required_fixes=self.policy['initial_good_fixes']
        self.last_position_fix=None;self.last_heading_fix=None
        self.recovery_reason='recovering_after_long_gap'

    def _predict_to(self,t):
        if self.ek is None:return
        elapsed=(t-self.state_time)*1e-9
        if elapsed<=0:return
        if self.last_imu is None or t-self.last_imu>round(self.policy['short_imu_gap_max_s']*1e9):
            raise RuntimeError('Attempt to propagate across an unbounded IMU gap')
        # Native kernel retains its original <=3 ms numerical integration rule.
        steps=max(1,int(np.ceil(elapsed/(self.gap/1e9))))
        for _ in range(steps):self.ek.predict(self.filtered[3:],self.filtered[:3],elapsed/steps)
        if self.active_gap is not None:
            # Additional independent uncertainty for the unobserved input.
            # The increment uses difference of squared elapsed durations so that
            # GNSS event partitioning does not multiply the uncertainty budget.
            old=max(0.,(self.missing_inflated_until-self.active_gap['start_ns'])*1e-9)
            new=(t-self.active_gap['start_ns'])*1e-9
            av=self.policy['missing_acceleration_std_mps2']**2
            gv=self.policy['missing_angular_rate_std_radps']**2
            self.ek.P[:3,:3]+=np.eye(3)*.25*av*(new**4-old**4)
            self.ek.P[3:6,3:6]+=np.eye(3)*av*(new**2-old**2)
            self.ek.P[6:9,6:9]+=np.eye(3)*gv*(new**2-old**2)
            self.missing_inflated_until=t;self.counts['short_gap_predictions']+=1
        self.state_time=t

    def _snapshot(self,t):
        antenna,_=self.ek.observation(self.filtered[:3]);yaw,_=self.ek.heading_observation()
        vehicle_tilt=Rotation.from_matrix(self.ek.r@mount_rotation(self.cfg).T).as_euler('ZYX')[1:]
        return dict(t=int(t),antenna=antenna[:3].copy(),velocity=antenna[3:].copy(),
                    rotation=self.ek.r.copy(),yaw=yaw,vehicle_tilt=vehicle_tilt)

    def _check_rejoin(self,t):
        anchor=self.rejoin_anchor
        if anchor is None:
            # Initial startup has no old geometry to stitch. If no trustworthy
            # pose was ever admitted, all previous poses were already blocked.
            return
        new=self._snapshot(t);dt=(t-anchor['t'])*1e-9
        residual=new['antenna']-anchor['antenna']-.5*(new['velocity']+anchor['velocity'])*dt
        position=float(np.linalg.norm(residual[:2]))
        bound=self.policy['rejoin_position_base_m']+.5*self.policy['rejoin_acceleration_bound_mps2']*dt**2
        # A yaw turn must not rotate mounting pitch into a false discontinuity.
        tilt=float(np.degrees(np.linalg.norm(new['vehicle_tilt']-anchor['vehicle_tilt'])))
        yaw=abs(float(np.degrees(wrap(new['yaw']-anchor['yaw']))))
        yaw_bound=self.policy['rejoin_yaw_base_deg']+self.policy['rejoin_yaw_rate_limit_deg_s']*dt
        continuous=bool(0<dt<=self.policy['max_rejoin_elapsed_s'] and position<=bound
                and tilt<=self.policy['rejoin_tilt_limit_deg'] and yaw<=yaw_bound)
        # gnss_priority records filter continuity here. The separate output gate
        # still checks the last admitted pose; this check never clears its latch.
        ok=True if self.gnss_priority else continuous
        self.join_ok=self.join_ok and ok
        self.join_result=dict(stamp_ns=int(t),previous_trusted_ns=anchor['t'],elapsed_s=dt,
            horizontal_motion_consistency_m=position,allowed_motion_consistency_m=bound,
            tilt_change_deg=tilt,yaw_change_deg=yaw,allowed_yaw_change_deg=yaw_bound,
            accepted=ok,continuity_ok=continuous,
            check_type=('gnss_priority: RTK fixed absolute position; continuity logged only' if self.gnss_priority else
                        'GNSS/attitude continuity gate; no LiDAR alignment or invented gap pose'))
        self.counts['rejoin_checks']+=1;self.counts['rejoin_refused']+=int(not ok)
        self.log('map_rejoin_check',**self.join_result);self.rejoin_anchor=None

    def _check_gnss_fallback(self,t,n,valid):
        self.fallback_ok=False;self.differenced_velocity=None
        if not valid:self.raw_good=0;return
        p=np.asarray(n['position_enu_m']);yaw=np.pi-np.deg2rad(n['heading_deg'])
        reported=np.asarray(n['ecef_std_m'])
        precise=bool(np.isfinite(reported).all() and reported.min()>0 and reported.max()<=self.policy['max_horizontal_std_m'])
        continuous=False
        if self.raw_anchor is not None:
            old_t,old_p,old_yaw=self.raw_anchor;dt=(t-old_t)*1e-9
            continuous=(0<dt<=self.policy['gnss_max_age_s'] and
                np.linalg.norm(p-old_p)<=self.policy['gnss_fallback_position_slack_m']+self.policy['gnss_fallback_speed_bound_mps']*dt and
                abs(np.degrees(wrap(yaw-old_yaw)))<=self.policy['rejoin_yaw_base_deg']+self.policy['rejoin_yaw_rate_limit_deg_s']*dt)
            if continuous:self.differenced_velocity=(p-old_p)/dt
        self.raw_good=(self.raw_good+1 if continuous else 1) if precise else 0
        self.raw_anchor=(t,p.copy(),yaw)
        self.fallback_ok=self.raw_good>=self.policy['initial_good_fixes']

    def process(self,t,events):
        self.last_event_ns=int(t)
        self.max_dependency=max(self.max_dependency,max(e['arrival'] for e in events))
        has_imu=any(e['kind']==0 for e in events)
        if self.last_imu is not None and t-self.last_imu>self.gap:
            if self.gnss_priority and (self.ek is None or self.gnss_only is not None):
                # GNSS still supports the published poses while the filter warms up.
                if self.ek is not None:
                    self.reset_gap(t)
                else:
                    self._restart_imu_warmup()
            else:
                if self.active_gap is None:self._begin_gap()
                if t-self.last_imu>round(self.policy['short_imu_gap_max_s']*1e9):self._long_gap(t)
        self._predict_to(t)
        observed=False
        for e in events:
            if e['kind']==0:
                if self.active_gap is not None:
                    self.active_gap['end_ns']=int(t)
                    is_long=self.long_gap_reset
                    self.counts['long_imu_gaps' if is_long else 'short_imu_gaps']+=1
                    self.log('imu_loss_interval',**self.active_gap,
                        duration_s=(t-self.active_gap['start_ns'])*1e-9,
                        treatment='reset_and_rejoin_gate' if is_long else 'bounded_prediction_map_forbidden',
                        state_preserved=not is_long)
                    self.last_gap_end=t;self.active_gap=None;self.long_gap_reset=False
                self.counts['imu_processed']+=1;self.imu.append((e['raw_stamp'],e['q']))
                if self.last_imu is None:self.first_imu=t
                x=np.asarray(e['x'])
                if self.zi is None:self.zi=sosfilt_zi(self.sos)[:,:,None]*x
                self.filtered,self.zi=filter_one(self.sos,x,self.zi)
                self.latest=e;self.last_imu=t;self.raw_last_imu=t
                continue
            self.counts['gnss_processed']+=1
            n=e['nav'];n.update(self.quality.pop(t,{}))
            geo=[n['latitude_deg'],n['longitude_deg'],n['ellipsoid_height_m']]
            position_good=bool(n['source_time_valid'] and n['position_type']==4 and n['satellites_used']>0 and np.isfinite(geo).all())
            heading_good=bool(n['source_time_valid'] and n['heading_flag_raw']==4 and n['satellites_used']>0 and np.isfinite(n['heading_deg']))
            vel=np.asarray(n['velocity_enu_mps']);std=np.asarray(n['velocity_std_mps'])
            velocity_good=bool(np.isfinite(np.r_[vel,std]).all() and np.min(std)>=0 and np.max(std)<=.5)
            if position_good:
                if not self.origin_ready:
                    self.cfg['geodetic_origin']=geo;self.origin_ready=True;self.mapper=self.map_type(self.cfg)
                n['position_enu_m']=enu_positions([n],self.cfg['geodetic_origin'])[0].tolist()
            else:self.counts['invalid_gnss']+=1
            n['accepted_input']=position_good and velocity_good
            n['velocity_valid']=velocity_good
            self._check_gnss_fallback(t,n,position_good and heading_good)
            if heading_good and position_good:self.nav.append((t,n))
            if self.ek is None:
                eligible=(self.first_imu is not None and t-self.first_imu>=500000000
                    and self.last_imu is not None and t-self.last_imu<=self.gap
                    and n['accepted_input'] and heading_good)
                if eligible:
                    z={'stamp_ns':np.array([self.last_imu]),'quat':np.array([self.latest['q']]),'gyro':np.array([self.latest['x'][:3]])}
                    pos,v,rot,_=initialized(z,[n],self.p);self.ek=HeadingESKF(pos,v,rot,self.p)
                    self.state_time=t;self.last_output=t-100000000
                    self.counts['initializations']+=1;observed=True
                    self.last_position_fix=t;self.last_heading_fix=t;self.last_update_good=True;self.good_fixes=1
                    self._check_rejoin(t)
                    self.log('quality_initialization',stamp_ns=t,chain=self.chain,join_ok=self.join_ok)
                    if self.gnss_only is not None:
                        self._gnss_only(t, n)
                elif self.gnss_priority and position_good and heading_good:
                    self._gnss_only(t,n)
                continue
            before=self._snapshot(t);position_used=False;heading_used=False
            split=self.policy['independent_observations']
            if n['accepted_input'] or (split and (position_good or velocity_good)):
                safe=dict(n)
                if not velocity_good:safe['velocity_std_mps']=[.5]*3
                R,quality=gnss_covariance(safe,self.p);self.ek.Rm=R
                measurement=self.ek.observation(self.filtered[:3])[0].copy()
                if position_good:measurement[:3]=n['position_enu_m']
                if velocity_good:measurement[3:]=vel
                if split:
                    update=self.ek.update_split(measurement,self.filtered[:3],position_good,velocity_good)
                    position_used=update['used']
                else:
                    predicted,nis,position_used=self.ek.update(measurement,self.filtered[:3],True)
                    update=dict(nis=float(nis),used=bool(position_used),predicted=predicted.tolist())
                observed=True;self.counts['updates_used']+=int(position_used);self.counts['updates_rejected']+=int(not position_used)
                self.log('gnss_position_velocity',stamp_ns=t,quality=quality,measurement=measurement.tolist(),**update)
                if position_used:self.last_position_fix=t
            if heading_good:
                hdop=n.get('hdop',1.);factor=max(1.,min(5.,hdop/1.5)) if np.isfinite(hdop) and hdop>0 else 1.
                h=self.ek.update_heading(n['heading_deg'],self.p['heading']['std_deg']*factor)
                heading_used=h['used'];self.counts['heading_used']+=int(heading_used)
                self.counts['heading_rejected']+=int(not heading_used)
                self.log('gnss_heading',stamp_ns=t,corrected_heading_deg=float(n['heading_deg']),**h);observed=True
                if heading_used:self.last_heading_fix=t
            else:self.counts['heading_invalid']+=1
            after=self._snapshot(t)
            correction=float(np.linalg.norm(after['antenna'][:2]-before['antenna'][:2]))
            heading_correction=abs(float(np.degrees(wrap(after['yaw']-before['yaw']))))
            if correction>self.policy['max_single_position_correction_m'] or heading_correction>self.policy['max_single_heading_correction_deg']:
                if self.last_good_anchor is not None:
                    self.counts['large_correction_blocks']+=1
                    if self.gnss_priority:self._degrade('large_gnss_correction')  # re-qualify on later fixes
                    else:self.join_ok=False
                    self.log('map_join_blocked',stamp_ns=t,position_correction_m=correction,heading_correction_deg=heading_correction,
                             permanent=not self.gnss_priority)
            if position_used and heading_used and self.active_gap is None:
                self.good_fixes+=1;self.last_update_good=True
            elif not self.gnss_priority or not self.policy['independent_observations'] or self.good_fixes<self.required_fixes:
                self._degrade('gnss_or_heading_rejected')
            if np.linalg.eigvalsh(self.ek.P)[0]<-1e-8:raise ValueError('Invalid navigation covariance')
            takeover=(self.gnss_priority and self.policy['gnss_fallback_on_rejection'] and self.fallback_ok
                      and not self.quality_at_state()['map_eligible'])
            if takeover and self.gnss_only is None:
                self.log('gnss_fallback_on_filter_quality',stamp_ns=t,reason=self.quality_at_state()['reason'],consistent_fixes=self.raw_good)
            if (self.gnss_only is not None or takeover) and position_good and heading_good:
                # Finish the GNSS interpolation through this fix before handing over.
                # This preserves increasing stamps and <=110 ms mapping support.
                self._gnss_only(t, n)
                if self.gnss_only is None:continue
                fused_center=self.ek.p+self.ek.r@self.center_lever
                gnss_center=self.gnss_only['p']+Rotation.from_quat(self.gnss_only['q']).apply(self.center_lever)
                if (self.gnss_only['supported'] and self.quality_at_state()['map_eligible'] and self.good_fixes>=self.policy['gnss_rejoin_good_fixes']
                        and np.linalg.norm(fused_center-gnss_center)<=self.policy['max_single_position_correction_m']
                        and abs(np.degrees(wrap(self.ek.heading_observation()[0]-(np.pi-np.deg2rad(n['heading_deg'])))))<=self.policy['max_single_heading_correction_deg']):
                    self.log('gnss_only_end', stamp_ns=int(t), chain=self.chain)
                    self.gnss_only = None
        period = round(1e9 / self.cfg.get('pose_output_hz', 50.))
        if (self.ek is not None and self.gnss_only is None and self.last_output != t
                and (t - self.last_output >= period or observed)):
            self.emit()

    def quality_at_state(self):
        t=int(self.state_time);std=np.sqrt(np.maximum(0.,np.diag(self.ek.P)))
        _,H=self.ek.heading_observation();yaw_std=float(np.degrees(np.sqrt(max(0.,float((H@self.ek.P@H.T)[0,0])))))
        pos_age=None if self.last_position_fix is None else (t-self.last_position_fix)*1e-9
        heading_age=None if self.last_heading_fix is None else (t-self.last_heading_fix)*1e-9
        if not self.join_ok:reason='rejoin_refused_new_map_required'
        elif self.active_gap is not None:reason='unsupported_imu_interval'
        elif self.good_fixes<self.required_fixes:reason=self.recovery_reason
        elif self.last_gap_end is not None and t-self.last_gap_end<self.policy['recovery_continuous_imu_s']*1e9:reason='waiting_continuous_imu'
        elif pos_age is None or pos_age>self.policy['gnss_max_age_s']:reason='stale_gnss'
        elif heading_age is None or heading_age>self.policy['heading_max_age_s']:reason='stale_heading'
        elif (max(std[:2])>self.policy['max_horizontal_std_m'] or std[2]>self.policy['max_vertical_std_m'] or
                max(np.degrees(std[6:9]))>self.policy['max_attitude_std_deg'] or yaw_std>self.policy['max_yaw_std_deg']):reason='covariance_exceeds_limit'
        else:reason='ready'
        # gnss_priority: during a GNSS loss the IMU carries the pose for imu_bridge_max_s. Good enough to keep
        # driving to the next fix, not to map: map_eligible stays false, drive_eligible tells the walk runtime.
        bridge=self.policy['imu_bridge_max_s']
        bridging=bool(self.gnss_priority and bridge>0 and reason in ('stale_gnss','stale_heading')
                      and pos_age is not None and heading_age is not None and max(pos_age,heading_age)<=bridge)
        fix_stamp = min(self.last_position_fix, self.last_heading_fix) if pos_age is not None and heading_age is not None else 0
        bridge_until = fix_stamp + round(bridge * 1e9) if bridging else 0
        return dict(schema=SCHEMA,stamp_ns=t,chain=int(self.chain),map_eligible=reason=='ready',reason=reason,
            drive_eligible=reason=='ready' or bridging,mode='imu_bridge' if bridging else 'fused',
            gnss_fix_stamp_ns=fix_stamp,imu_bridge_until_ns=bridge_until,
            position_std_m=std[:3].tolist(),rotation_std_deg=np.degrees(std[6:9]).tolist(),yaw_std_deg=yaw_std,
            gnss_age_s=pos_age,heading_age_s=heading_age,consecutive_good_fixes=self.good_fixes,
            required_good_fixes=self.required_fixes,join_ok=bool(self.join_ok),
            covariance_kind='ESKF estimate, not independent accuracy')

    def stream_status(self):
        if self.gnss_only is not None and self.gnss_only['t'] in self.pose_quality:
            q = dict(self.pose_quality[self.gnss_only['t']])
            if self.now - self.gnss_only['t'] > 1_000_000_000:
                q.update(map_eligible=False, drive_eligible=False, reason='navigation_source_frontier_stalled')
            return q
        if self.ek is None:
            return dict(schema=SCHEMA,stamp_ns=self.last_event_ns,chain=int(self.chain),
                map_eligible=False,drive_eligible=False,reason='no_initialized_pose')
        q=self.quality_at_state()
        if self.now-self.state_time>1_000_000_000:
            q.update(map_eligible=False,drive_eligible=False,reason='navigation_source_frontier_stalled')
        return q

    def emit(self):
        if self.gnss_only is not None:
            return
        if self.gnss_priority and self.quality_at_state()['map_eligible']:
            reference=self._output_reference(self.state_time,self.ek.p,self.ek.r)
            self._check_output_join(reference)
            if self.join_ok:self.last_admitted=reference
        super().emit();q=self.quality_at_state();self.pose_quality[q['stamp_ns']]=q
        self.quality_file.write(json.dumps(q,separators=(',',':'))+'\n')
        self.counts['map_eligible_poses' if q['map_eligible'] else 'map_blocked_poses']+=1
        if q['map_eligible']:self.last_good_anchor=self._snapshot(q['stamp_ns'])
        if self.gnss_priority and q['map_eligible']:self.last_tilt=tuple(Rotation.from_matrix(self.ek.r@self.mount.T).as_euler('ZYX')[1:])
        cutoff=q['stamp_ns']-11_000_000_000
        while self.pose_quality and next(iter(self.pose_quality))<cutoff:self.pose_quality.popitem(last=False)
        while self.unsupported_intervals and self.unsupported_intervals[0]['end_ns'] is not None and self.unsupported_intervals[0]['end_ns']<cutoff:self.unsupported_intervals.popleft()

    def save(self,extra=None):
        self.quality_file.flush()
        return super().save(dict(pose_quality_schema=SCHEMA,pose_quality_policy=self.policy,
            short_gap_prediction_not_mapping_support=True,geometric_alignment=False,
            unsupported_intervals_tail=list(self.unsupported_intervals),**(extra or {})))

    def close(self):
        self.quality_file.close();super().close()
