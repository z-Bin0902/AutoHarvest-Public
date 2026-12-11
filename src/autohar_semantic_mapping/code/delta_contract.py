"""Versioned point-map upsert/delete messages; no ROS package metadata changes."""
from array import array
import numpy as np
from sensor_msgs.msg import PointCloud2,PointField

DTYPE=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('semantic','<u2'),('confidence','<f4'),
                ('flags','<u2'),('active','u1'),('layer','u1'),('kx','<i4'),('ky','<i4'),('kz','<i4'),
                ('rgb','<u4'),('observed_s','<f4')])
def message(rows,t,frame):
    a=np.asarray(rows,dtype=DTYPE);m=PointCloud2();m.header.frame_id=frame
    m.header.stamp.sec=t//10**9;m.header.stamp.nanosec=t%10**9
    m.height=1;m.width=len(a);m.point_step=DTYPE.itemsize;m.row_step=m.width*m.point_step;m.is_dense=True
    for name in DTYPE.names:
        d=DTYPE.fields[name][0];typ={('f',4):7,('u',2):4,('u',1):2,('i',4):5,('u',4):6}[(d.kind,d.itemsize)]
        m.fields.append(PointField(name=name,offset=DTYPE.fields[name][1],datatype=typ,count=1))
    m.data=array('B',a.tobytes());return m
def values(msg):
    if msg.point_step!=DTYPE.itemsize or msg.is_bigendian:raise ValueError('Invalid map delta schema')
    return np.frombuffer(msg.data,dtype=DTYPE)
