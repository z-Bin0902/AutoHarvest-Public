"""Existing fixed-parameter IMU/GNSS ESKF numerical core, packaged without tuning."""
import numpy as np
from scipy.spatial.transform import Rotation
I3=np.eye(3)
I15=np.eye(15)
GRAVITY=np.array([0.,0.,-9.81])

def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


class ESKF:
    """Right/local attitude error; error ordering p,v,theta,ba,bg."""
    def __init__(self,p,v,r,protocol):
        self.p=p.copy();self.v=v.copy();self.r=r.copy()
        self.ba=np.zeros(3);self.bg=np.zeros(3)
        self.protocol=protocol
        self.lever=np.array(protocol['lever_arm_imu_to_left_antenna_m'])
        std=protocol['initial_std']
        sig=np.r_[std['position_m'],std['velocity_mps'],
                  np.deg2rad(std['rotation_deg']),std['acc_bias_mps2'],std['gyro_bias_radps']]
        self.P=np.diag(sig**2)
        ms=protocol['measurement_std']
        self.Rm=np.diag(np.r_[ms['position_enu_m'],ms['velocity_enu_mps']]**2)
        q=protocol['process_noise_density']
        self.Qc=np.diag(np.r_[np.zeros(3),np.full(3,q['acc']**2),np.full(3,q['gyro']**2),
                            np.full(3,q['acc_bias_rw']**2),np.full(3,q['gyro_bias_rw']**2)])

    def predict(self,acc,gyro,dt):
        if dt<=0:return
        assert dt <= self.protocol['max_imu_gap_s']+1e-10
        f=acc-self.ba;w=gyro-self.bg
        rm=self.r@Rotation.from_rotvec(w*dt*.5).as_matrix()
        aw=rm@f+GRAVITY
        self.p+=self.v*dt+.5*aw*dt*dt
        self.v+=aw*dt
        F=np.zeros((15,15));F[:3,3:6]=I3
        F[3:6,6:9]=-rm@skew(f);F[3:6,9:12]=-rm
        F[6:9,6:9]=-skew(w);F[6:9,12:15]=-I3
        phi=I15+F*dt+.5*(F@F)*dt*dt
        fq=F@self.Qc
        qd=self.Qc*dt+.5*(fq+fq.T)*dt**2+(fq@F.T)*dt**3/3
        self.P=phi@self.P@phi.T+qd
        self.P=(self.P+self.P.T)*.5
        self.r=self.r@Rotation.from_rotvec(w*dt).as_matrix()

    def observation(self,gyro):
        w=gyro-self.bg
        d=np.cross(w,self.lever)
        z=np.r_[self.p+self.r@self.lever,self.v+self.r@d]
        H=np.zeros((6,15));H[:3,:3]=I3;H[3:,3:6]=I3
        H[:3,6:9]=-self.r@skew(self.lever)
        H[3:,6:9]=-self.r@skew(d)
        H[3:,12:15]=self.r@skew(self.lever)
        return z,H

    def inject(self,dx):
        self.p+=dx[:3];self.v+=dx[3:6]
        self.r=self.r@Rotation.from_rotvec(dx[6:9]).as_matrix()
        self.ba+=dx[9:12];self.bg+=dx[12:15]

    def update(self,measurement,gyro,allowed):
        predicted,H=self.observation(gyro)
        residual=measurement-predicted
        S=H@self.P@H.T+self.Rm
        nis=float(residual@np.linalg.solve(S,residual))
        accepted=bool(allowed and nis<=self.protocol['nis_gate_dof6'])
        if accepted:
            K=np.linalg.solve(S,H@self.P).T
            dx=K@residual
            self.inject(dx)
            a=I15-K@H
            self.P=a@self.P@a.T+K@self.Rm@K.T
            reset=I15.copy();reset[6:9,6:9]=I3-.5*skew(dx[6:9])
            self.P=reset@self.P@reset.T
            self.P=(self.P+self.P.T)*.5
        return predicted,nis,accepted


def initialized(z,nav,protocol):
    t0=nav[0]['stamp_ns'];idx=np.searchsorted(z['stamp_ns'],t0,side='right')-1
    r=Rotation.from_quat(z['quat'][idx]).as_matrix()
    forward=np.array(protocol['vehicle_forward_in_imu'])
    rf=r@forward
    yaw=np.arctan2(rf[1],rf[0]);target=np.pi-np.deg2rad(nav[0]['heading_deg'])
    r=Rotation.from_euler('z',wrap(target-yaw)).as_matrix()@r
    lever=np.array(protocol['lever_arm_imu_to_left_antenna_m'])
    p=np.array(nav[0]['position_enu_m'])-r@lever
    v=np.array(nav[0]['velocity_enu_mps'])-r@np.cross(z['gyro'][idx],lever)
    return p,v,r,idx


