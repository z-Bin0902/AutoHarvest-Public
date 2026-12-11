"""Algebraic vectorization of NavigationMap.fused_transform (same nlerp/time rules)."""
import numpy as np
from types import FunctionType
from pkg_harvester_localization.navigation_stream import NavigationMap
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from bindings import NATIVE
import ctypes as C
_lib=C.CDLL(str(NATIVE/'libnavigation_native.so'))
_lib.transform_points.argtypes=[C.c_void_p]*4+[C.c_int64]+[C.c_void_p]*2+[C.c_int64]+[C.c_void_p]*4
_lib.transform_points.restype=C.c_int

def rotate(q,v):
    u=q[:,:3];s=q[:,3:4];cross=np.cross(u,v)
    return v+2*(s*cross+np.cross(u,cross))

def vector_transform(nav,points,times):
    rows=list(nav.poses)
    if len(rows)<2:raise PoseSupportError('Waiting for initialized fused poses')
    ts=np.array([r[0] for r in rows],np.int64)
    if times.min()<ts[0] or times.max()>ts[-1]:raise PoseSupportError('Outside currently available fused support')
    right=np.minimum(np.searchsorted(ts,times,side='left'),len(ts)-1)
    left=np.where(ts[right]==times,right,np.maximum(0,right-1));dt=ts[right]-ts[left];chain=np.array([r[1] for r in rows])
    if np.any(chain[left]!=chain[right]) or np.any(dt>110000000):raise PoseSupportError('Real gap/reinitialization in fused support')
    w=np.divide(times-ts[left],dt,out=np.zeros(len(times)),where=dt>0)[:,None]
    pos=np.array([r[2] for r in rows]);quat=np.array([r[3] for r in rows]);q0=quat[left]
    q1=quat[right]*np.where((q0*quat[right]).sum(1)>=0,1.,-1.)[:,None]
    q=(1-w)*q0+w*q1;q/=np.linalg.norm(q,axis=1)[:,None];position=(1-w)*pos[left]+w*pos[right]
    local=points[:,:3].astype(np.float64)@np.asarray(nav.cfg['lidar_to_imu_rotation']).reshape(3,3).T
    lever=np.asarray(nav.cfg['lidar_in_imu_m'])[None,:]
    origins=position+rotate(q,np.broadcast_to(lever,local.shape));world=position+rotate(q,local+lever)
    return np.column_stack([world,points[:,3]]).astype(np.float32),origins

def fused_transform(nav,points,times):
    rows=list(nav.poses)
    if len(rows)<2:raise PoseSupportError('Waiting for initialized fused poses')
    ts=np.ascontiguousarray([r[0] for r in rows],np.int64);chain=np.ascontiguousarray([r[1] for r in rows],np.int64)
    pos=np.ascontiguousarray([r[2] for r in rows],np.float64);q=np.ascontiguousarray([r[3] for r in rows],np.float64)
    pts=np.ascontiguousarray(points,np.float32);t=np.ascontiguousarray(times,np.int64)
    lever=np.ascontiguousarray(nav.cfg['lidar_in_imu_m'],np.float64);ril=np.ascontiguousarray(nav.cfg['lidar_to_imu_rotation'],np.float64)
    out=np.empty((len(pts),4),np.float32);orig=np.empty((len(pts),3),np.float64)
    err=_lib.transform_points(*[x.ctypes.data for x in [ts,chain,pos,q]],len(rows),pts.ctypes.data,t.ctypes.data,len(pts),
        lever.ctypes.data,ril.ctypes.data,out.ctypes.data,orig.ctypes.data)
    if err:raise PoseSupportError('Outside currently available fused support' if err==1 else 'Real gap/reinitialization in fused support')
    return out,orig

class FastNavigation(NavigationMap):
    fused_transform=staticmethod(fused_transform)

def bind_geometry(function):
    context=dict(function.__globals__,NavigationMap=FastNavigation)
    return FunctionType(function.__code__,context,function.__name__,function.__defaults__,function.__closure__)
