from bindings import NATIVE
import ctypes as C
import numpy as np
from heading_filter import HeadingESKF as Reference
# These two bounded single-sample kernels take tens of microseconds.
# Keep the GIL across each call: CDLL releases/reacquires it, causing millisecond
# hand-offs to the ROS receive thread at 500 Hz. No numerical kernel is changed.
# Measured replay/contended-call evidence: REALTIME_REPLAY_OPTIMIZATION_20261104.md.
lib=C.PyDLL(str(NATIVE/'libnavigation_native.so'))
lib.eskf_predict.argtypes=[C.c_void_p]*9+[C.c_double]
lib.eskf_predict.restype=None
lib.sos_one.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
lib.sos_one.restype=None
class HeadingESKF(Reference):
    def predict(self,acc,gyro,dt):
        if dt<=0:return
        if dt>self.protocol['max_imu_gap_s']+1e-10:raise ValueError('IMU gap; native propagation refused')
        for name in ['p','v','r','P','ba','bg','Qc']:setattr(self,name,np.ascontiguousarray(getattr(self,name),np.float64))
        acc=np.ascontiguousarray(acc,np.float64);gyro=np.ascontiguousarray(gyro,np.float64)
        a=[self.p,self.v,self.r,self.P,self.ba,self.bg,acc,gyro,self.Qc]
        lib.eskf_predict(*[x.ctypes.data for x in a],dt)
def filter_one(sos,x,zi):
    if sos.ndim!=2 or sos.shape[1]!=6 or np.any(sos[:,3]!=1):raise ValueError('Normalized SOS required')
    sos=np.ascontiguousarray(sos,np.float64);x=np.ascontiguousarray(x,np.float64);zi=np.ascontiguousarray(zi,np.float64);y=np.empty(6)
    lib.sos_one(sos.ctypes.data,len(sos),zi.ctypes.data,x.ctypes.data,y.ctypes.data)
    return y,zi
