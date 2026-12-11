"""Read-only extension of the existing ESKF: quality-weighted GNSS + heading."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from pkg_harvester_localization.inertial_filter import ESKF as OriginalESKF, skew, wrap, I3, I15
from rigid_reference import reference_from_imu, reference_velocity

class HeadingESKF(OriginalESKF):
    def observation(self, gyro):
        # Both the GNSS observation and the display use the same rotated lever.
        w=gyro-self.bg;d=np.cross(w,self.lever)
        z=np.r_[reference_from_imu(self.p,self.r,self.lever),
                reference_velocity(self.v,self.r,w,self.lever)]
        H=np.zeros((6,15));H[:3,:3]=I3;H[3:,3:6]=I3
        H[:3,6:9]=-self.r@skew(self.lever)
        H[3:,6:9]=-self.r@skew(d);H[3:,12:15]=self.r@skew(self.lever)
        return z,H


    def update_split(self, measurement, gyro, position_ok=True, velocity_ok=True):
        predicted, h0 = self.observation(gyro)
        blocks = []
        for b, allowed in enumerate((position_ok, velocity_ok)):
            sl = slice(3*b, 3*b+3)
            h = h0[sl]; residual = measurement[sl]-predicted[sl]
            s = h@self.P@h.T+self.Rm[sl,sl]
            nis = float(residual@np.linalg.solve(s,residual))
            used = bool(allowed and np.isfinite(nis) and nis <= self.protocol.get('nis_gate_dof3',16.26623619623813))
            blocks.append(dict(nis=nis if np.isfinite(nis) else None, used=used,
                               residual=residual.tolist(),innovation_std=np.sqrt(np.diag(s)).tolist()))
        for b, block in enumerate(blocks):
            if not block['used']:continue
            sl=slice(3*b,3*b+3);pred,hfull=self.observation(gyro);h=hfull[sl];rm=self.Rm[sl,sl]
            s=h@self.P@h.T+rm;k=np.linalg.solve(s,h@self.P).T
            dx=k@(measurement[sl]-pred[sl]);self.inject(dx)
            a=I15-k@h;self.P=a@self.P@a.T+k@rm@k.T
            reset=I15.copy();reset[6:9,6:9]=I3-.5*skew(dx[6:9])
            self.P=reset@self.P@reset.T;self.P=(self.P+self.P.T)*.5
        return dict(used=blocks[0]['used'],position_used=blocks[0]['used'],velocity_used=blocks[1]['used'],
                    blocks=blocks,predicted=predicted.tolist(),gate='independent_position_velocity')

    def heading_observation(self):
        forward=np.asarray(self.protocol['vehicle_forward_in_imu'])
        f=self.r@forward;den=float(f[0]**2+f[1]**2)
        if den<1e-8:raise ValueError('Vehicle forward axis has no horizontal support')
        H=np.zeros((1,15));H[0,6:9]=np.array([-f[1],f[0],0.])@(-self.r@skew(forward))/den
        return float(np.arctan2(f[1],f[0])),H

    def update_heading(self, heading_deg, std_deg, allowed=True):
        predicted,H=self.heading_observation()
        # Existing project convention: corrected dual-antenna baseline heading,
        # north-zero clockwise; vehicle ENU yaw = pi - heading (not pi/2-heading).
        target=np.pi-np.deg2rad(heading_deg);residual=float(wrap(target-predicted))
        R=np.deg2rad(std_deg)**2;S=float((H@self.P@H.T)[0,0]+R);nis=residual**2/S
        used=bool(allowed and np.isfinite(nis) and nis<=self.protocol['heading']['nis_gate_dof1'])
        if used:
            K=self.P@H.T/S;dx=K[:,0]*residual;self.inject(dx)
            A=I15-K@H;self.P=A@self.P@A.T+(K@K.T)*R
            reset=I15.copy();reset[6:9,6:9]=I3-.5*skew(dx[6:9])
            self.P=reset@self.P@reset.T;self.P=(self.P+self.P.T)*.5
        return dict(residual_deg=float(np.rad2deg(residual)),nis=float(nis),used=used,
                    std_deg=float(std_deg),predicted_yaw_deg=float(np.rad2deg(predicted)))

def gnss_covariance(nav, protocol):
    """Reported ECEF diagonal covariance -> ENU, plus conservative std floors.

    Device does not publish cross-covariances or heading std. That limitation
    and the configured heading variance are recorded, never invented as data.
    """
    cfg=protocol['gnss_priority'];floor=np.asarray(cfg['position_std_floor_m'])
    lat,lon=np.deg2rad([nav['latitude_deg'],nav['longitude_deg']])
    E=np.array([[-np.sin(lon),np.cos(lon),0],[-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)],
                [np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]])
    std=np.asarray(nav.get('ecef_std_m',[np.nan]*3))
    reported=bool(np.isfinite(std).all() and np.all(std>0) and np.max(std)<100)
    cov=E@np.diag(std**2)@E.T if reported else np.diag(np.asarray(cfg['position_std_fallback_m'])**2)
    # Preserve reported covariance/correlation; add diagonal variance to meet floors.
    cov+=np.diag(np.maximum(0.,floor**2-np.diag(cov)))
    hdop=nav.get('hdop',np.nan)
    factor=max(1.,min(10.,float(hdop)/cfg['hdop_reference'])) if np.isfinite(hdop) and hdop>0 else 1.
    cov*=factor**2
    velocity=np.maximum(np.asarray(nav['velocity_std_mps']),cfg['velocity_std_floor_mps'])
    R=np.zeros((6,6));R[:3,:3]=cov;R[3:,3:]=np.diag(velocity**2)*factor**2
    return R,dict(reported_ecef_std_used=reported,hdop_factor=factor,std=np.sqrt(np.diag(R)).tolist())
