"""ROS layouts and confirmed nominal calibration; source points are never rewritten."""
from array import array
from copy import deepcopy
from collections import OrderedDict
from pathlib import Path
import numpy as np
import yaml
from sensor_msgs.msg import PointCloud2,PointField
from autohar_lidar_camera_preview.projection import decode_point_cloud,validate_nominal_geometry
from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry,projection_parameters
from .core import UNKNOWN


def load_configs(geometry_path,projection_path,mount_path):
    geometry=yaml.safe_load(Path(geometry_path).read_text())
    geometry={k:geometry[k] for k in ['input_lidar_frame','range_m','mount_pitch_deg','self_filter']}
    projection=yaml.safe_load(Path(projection_path).read_text())['/**']['ros__parameters']
    mount=load_mount_geometry(mount_path);projection.update(projection_parameters(mount))
    if projection['calibration_state']!='uncalibrated_nominal_preview_only' or any(projection['distortion_coefficients']):
        raise ValueError('this adapter only supports the explicitly nominal zero-distortion preview')
    validate_nominal_geometry(projection['r_camera_lidar'],projection['camera_center_in_lidar_m'],projection['t_camera_lidar_m'])
    if projection['expected_lidar_frame']!=geometry['input_lidar_frame']:raise ValueError('inconsistent lidar frames')
    if not np.isclose(mount['lidar_mount_rpy_deg'][1],geometry['mount_pitch_deg']):raise ValueError('inconsistent shared mount pitch')
    return geometry,projection


def stamp(message):return message.header.stamp.sec*10**9+message.header.stamp.nanosec


def decode_cloud(message):
    return decode_point_cloud(message.data,message.fields,message.point_step,message.row_step,
                              message.width,message.height,message.is_bigendian)[0]



def decode_intensity(message):
    """Read the original scalar return-strength field; no clipping or calibration."""
    fields=[f for f in message.fields if f.name=='intensity']
    if not fields:return None
    formats={1:'i1',2:'u1',3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',8:'f8'}
    if len(fields)!=1 or fields[0].count!=1 or fields[0].datatype not in formats:
        raise ValueError('unsupported scalar intensity field')
    f=fields[0];dtype=np.dtype(('>' if message.is_bigendian else '<')+formats[f.datatype])
    if f.offset<0 or f.offset+dtype.itemsize>message.point_step or message.row_step<message.width*message.point_step or len(message.data)<message.height*message.row_step:
        raise ValueError('invalid intensity field layout')
    return np.ndarray((message.height,message.width),dtype=dtype,buffer=message.data,offset=f.offset,
                      strides=(message.row_step,message.point_step)).reshape(-1).astype(np.float64)


def decode_map(message,encoding):
    if message.encoding!=encoding:raise ValueError('unexpected semantic image encoding')
    dtype=np.dtype(('>' if message.is_bigendian else '<')+('u2' if encoding=='16UC1' else 'f4'))
    h,w=message.height,message.width
    if not 0<h<=4096 or not 0<w<=4096 or message.step<w*dtype.itemsize or len(message.data)<h*message.step:
        raise ValueError('invalid semantic image layout')
    return np.ndarray((h,w),dtype=dtype,buffer=message.data,strides=(message.step,dtype.itemsize)).copy()


def region_colors(ids):
    x=np.asarray(ids,dtype=np.uint64)*2654435761
    rgb=np.column_stack((50+(x%206),50+((x>>8)%206),50+((x>>16)%206))).astype(np.uint32)
    rgb[np.asarray(ids)==0]=90
    return rgb


class RegionColorCache:
    """Assign colors only to new region IDs; full messages still retain all returns."""
    def __init__(self,limit=65536):
        self.colors=OrderedDict();self.limit=limit;self.new_ids=0;self.reused_ids=0

    def packed(self,regions):
        ids,inverse=np.unique(np.asarray(regions,dtype=np.uint32),return_inverse=True)
        missing=np.array([i for i in ids if int(i) not in self.colors],dtype=np.uint32)
        self.new_ids=int(np.count_nonzero(missing));self.reused_ids=int(np.count_nonzero(ids))-self.new_ids
        if len(missing):
            rgb=region_colors(missing);values=(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2]
            for i,value in zip(missing,values):self.colors[int(i)]=int(value)
        values=np.array([self.colors[int(i)] for i in ids],dtype=np.uint32)
        for i in ids:self.colors.move_to_end(int(i))
        while len(self.colors)>self.limit:self.colors.popitem(last=False)
        return values[inverse]


def enrich(message,regions,labels=None,scores=None,status=None,palette=None,packed_rgb=None):
    n=message.width*message.height
    labels=np.full(n,UNKNOWN,dtype=np.uint16) if labels is None else np.asarray(labels)
    scores=np.zeros(n,dtype=np.float32) if scores is None else np.asarray(scores)
    status=np.ones(n,dtype=np.uint8) if status is None else np.asarray(status)
    if any(len(v)!=n for v in [regions,labels,scores,status]):raise ValueError('point metadata length mismatch')
    names=['region_id','semantic_label','semantic_status','semantic_confidence','rgb']
    if set(names)&{f.name for f in message.fields}:raise ValueError('source contains reserved region fields')
    base=message.point_step;stride=base+16
    if base<=0 or message.row_step<message.width*base or len(message.data)<message.height*message.row_step:
        raise ValueError('invalid cloud layout')
    raw=np.ndarray((message.height,message.width,base),dtype=np.uint8,buffer=message.data,strides=(message.row_step,base,1))
    output=np.zeros((message.height,message.width,stride),dtype=np.uint8);output[:,:,:base]=raw
    endian='>' if message.is_bigendian else '<'
    offsets=[base,base+4,base+6,base+8,base+12]
    dt=np.dtype(dict(names=names,formats=[endian+'u4',endian+'u2','u1',endian+'f4',endian+'u4'],offsets=offsets,itemsize=stride))
    rec=output.reshape(-1).view(dt).reshape(-1)
    for key,value in zip(names[:4],[regions,labels,status,scores]):rec[key]=value
    if packed_rgb is not None:
        if np.asarray(packed_rgb).shape!=(n,):raise ValueError('cached color length mismatch')
        rec['rgb']=packed_rgb
    elif palette is not None:
        known=labels!=UNKNOWN
        if np.any(labels[known]>=len(palette)):raise ValueError('label outside palette')
        colors=np.asarray(palette,dtype=np.uint32)
        lookup=(colors[:,0]<<16)|(colors[:,1]<<8)|colors[:,2]
        rec['rgb']=(90<<16)|(90<<8)|90;rec['rgb'][known]=lookup[labels[known]]
    else:
        colors=region_colors(regions)
        rec['rgb']=(colors[:,0]<<16)|(colors[:,1]<<8)|colors[:,2]
    result=PointCloud2();result.header=deepcopy(message.header);result.height=message.height;result.width=message.width
    result.is_bigendian=message.is_bigendian;result.is_dense=message.is_dense
    result.point_step=stride;result.row_step=stride*message.width;result.fields=deepcopy(message.fields)
    for key,offset,typ in zip(names,offsets,[6,4,2,7,7]):result.fields.append(PointField(name=key,offset=offset,datatype=typ,count=1))
    result.data=array('B',output.tobytes());return result


def columns_message(columns,header):
    names=['x','y','z','ref_z_min','ref_z_max','ref_z_std','point_count']
    dt=np.dtype([(k,'<u4' if k=='point_count' else '<f4') for k in names]);a=np.zeros(len(columns['xyz']),dtype=dt)
    for i,k in enumerate(names[:3]):a[k]=columns['xyz'][:,i]
    for k in names[3:]:a[k]=columns[k]
    out=PointCloud2();out.header=deepcopy(header);out.height=1;out.width=len(a);out.is_dense=True
    out.point_step=dt.itemsize;out.row_step=len(a)*dt.itemsize
    out.fields=[PointField(name=k,offset=i*4,datatype=6 if k=='point_count' else 7,count=1) for i,k in enumerate(names)]
    out.data=array('B',a.tobytes());return out



def boundary_message(features,geometry,header,cell_m):
    """Derived XY cell-face traces of confirmed boundaries; not original returns."""
    from pkg_harvester_localization.harvest_map import mount_rotation
    pairs=features.get('forbidden_pairs',np.empty((0,2),dtype=int))
    points=[]
    if len(pairs):
        a,b=pairs.T;keys=features['keys'];delta=keys[b]-keys[a]
        if np.any(np.sum(np.abs(delta),axis=1)!=1):raise ValueError('boundary display needs face neighbours')
        mid=(keys[a]+keys[b]+1)*(.5*cell_m)
        direction=np.column_stack((-delta[:,1],delta[:,0]))
        xy=mid[:,None,:]+direction[:,None,:]*np.linspace(-.5,.5,5)[None,:,None]*cell_m
        z=(features['z'][a,1]+features['z'][b,1])*.5
        reference=np.concatenate((xy,np.broadcast_to(z[:,None,None],(len(z),5,1))),axis=2).reshape(-1,3)
        if 'frame_to_local_rotation' in features:
            reference=(reference-features['frame_to_local_translation'])@features['frame_to_local_rotation']
        points=reference@mount_rotation(geometry)
    values=np.zeros(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
    if len(points):
        for i,k in enumerate(['x','y','z']):values[k]=np.asarray(points)[:,i]
        values['rgb']=np.uint32((240<<16)|(60<<8)|60)
    message=PointCloud2();message.header=deepcopy(header);message.height=1;message.width=len(values)
    message.point_step=16;message.row_step=len(values)*16;message.is_dense=True
    message.fields=[PointField(name=k,offset=4*i,datatype=7,count=1) for i,k in enumerate(['x','y','z','rgb'])]
    message.data=array('B',values.tobytes());return message
