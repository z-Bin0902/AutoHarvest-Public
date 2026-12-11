"""Causal navigation adapter with continuous heading and stronger good GNSS."""
import numpy as np
from scipy.signal import sosfilt,sosfilt_zi
from pkg_harvester_localization.navigation_stream import NavigationMap as OriginalNavigation
from rigid_reference import initialized
from pkg_harvester_localization.harvest_geometry import enu_positions
from heading_filter import gnss_covariance
from navigation_acceleration import HeadingESKF,filter_one

class NavigationMap(OriginalNavigation):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.quality={}
        self.counts.update(heading_used=0,heading_rejected=0,heading_invalid=0)

    def push(self,topic,msg,receipt_ns):
        if topic=='gnss':
            t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            self.quality[t]=dict(ecef_std_m=[msg.ecef_x_std_m,msg.ecef_y_std_m,msg.ecef_z_std_m],
                hdop=msg.hdop,pdop=msg.pdop,raw_heading_deg=msg.heading_deg)
        super().push(topic,msg,receipt_ns)

    def process(self,t,events):
        self.max_dependency=max(self.max_dependency,max(e['arrival'] for e in events))
        if self.last_imu is not None and t-self.last_imu>self.gap:self.reset_gap(t)
        if self.ek is not None:
            self.ek.predict(self.filtered[3:],self.filtered[:3],(t-self.state_time)*1e-9);self.state_time=t
        observed=False
        for e in events:
            if e['kind']==0:
                self.counts['imu_processed']+=1;self.imu.append((e['raw_stamp'],e['q']))
                if self.last_imu is None:self.first_imu=t
                x=np.asarray(e['x'])
                if self.zi is None:self.zi=sosfilt_zi(self.sos)[:,:,None]*x
                y,self.zi=filter_one(self.sos,x,self.zi)
                self.filtered=y;self.latest=e;self.last_imu=t
                continue
            self.counts['gnss_processed']+=1;n=e['nav'];n.update(self.quality.pop(t,{}))
            geo=[n['latitude_deg'],n['longitude_deg'],n['ellipsoid_height_m']]
            valid_time=bool(n['source_time_valid'])
            position_good=bool(valid_time and n['position_type']==4 and n['satellites_used']>0 and np.isfinite(geo).all())
            heading_good=bool(valid_time and n['heading_flag_raw']==4 and n['satellites_used']>0 and np.isfinite(n['heading_deg']))
            vel=np.asarray(n['velocity_enu_mps']);std=np.asarray(n['velocity_std_mps'])
            velocity_good=bool(np.isfinite(np.r_[vel,std]).all() and np.min(std)>=0 and np.max(std)<=.5)
            if position_good:
                if not self.origin_ready:self.cfg['geodetic_origin']=geo;self.origin_ready=True;self.mapper=self.map_type(self.cfg)
                n['position_enu_m']=enu_positions([n],self.cfg['geodetic_origin'])[0].tolist()
            else:self.counts['invalid_gnss']+=1
            n['accepted_input']=position_good and velocity_good
            if heading_good and position_good:self.nav.append((t,n))
            if self.ek is None:
                eligible=self.first_imu is not None and t-self.first_imu>=500000000 and n['accepted_input'] and heading_good
                if eligible:
                    z={'stamp_ns':np.array([self.last_imu]),'quat':np.array([self.latest['q']]),'gyro':np.array([self.latest['x'][:3]])}
                    pos,v,rot,_=initialized(z,[n],self.p);self.ek=HeadingESKF(pos,v,rot,self.p)
                    self.state_time=t;self.last_output=t-100000000;self.counts['initializations']+=1;observed=True
                continue
            if n['accepted_input']:
                R,quality=gnss_covariance(n,self.p);self.ek.Rm=R
                predicted,nis,used=self.ek.update(np.array(n['position_enu_m']+n['velocity_enu_mps']),self.filtered[:3],True)
                observed=True;self.counts['updates_used']+=int(used);self.counts['updates_rejected']+=int(not used)
                self.log('gnss_position_velocity',stamp_ns=t,nis=float(nis),used=bool(used),quality=quality,
                         measurement=n['position_enu_m']+n['velocity_enu_mps'],predicted=predicted.tolist())
            if heading_good:
                hdop=n.get('hdop',1.);factor=max(1.,min(5.,hdop/1.5)) if np.isfinite(hdop) and hdop>0 else 1.
                h=self.ek.update_heading(n['heading_deg'],self.p['heading']['std_deg']*factor)
                self.counts['heading_used']+=int(h['used']);self.counts['heading_rejected']+=int(not h['used'])
                self.log('gnss_heading',stamp_ns=t,corrected_heading_deg=float(n['heading_deg']),**h);observed=True
            else:self.counts['heading_invalid']+=1
            if np.linalg.eigvalsh(self.ek.P)[0]<-1e-8:raise ValueError('Invalid navigation covariance')
        period=round(1e9/self.cfg.get('pose_output_hz',50.))
        if self.ek is not None and (t-self.last_output>=period or observed):self.emit()
