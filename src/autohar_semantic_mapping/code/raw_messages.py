"""Keep the bounded latest-message queues serialized; decode only consumed frames."""
import struct
from types import SimpleNamespace
from rclpy.serialization import deserialize_message

def raw_stamp(payload):
    if payload[:2]!=b'\x00\x01':raise ValueError('Expected little-endian CDR')
    sec,ns=struct.unpack_from('<iI',payload,4)
    return sec*10**9+ns

class LazyMessage:
    def __init__(self,payload,cls,image=False):
        self._payload=payload;self._cls=cls;self._decoded=None
        t=raw_stamp(payload);n=struct.unpack_from('<I',payload,12)[0]
        if n<1 or n>1024:raise ValueError('Invalid source frame ID')
        frame=payload[16:16+n-1].decode('utf8')
        self.header=SimpleNamespace(stamp=SimpleNamespace(sec=t//10**9,nanosec=t%10**9),frame_id=frame)
        if image:
            pos=(16+n+3)&~3
            self.height,self.width=struct.unpack_from('<II',payload,pos)

    def __getattr__(self,name):
        if self._decoded is None:self._decoded=deserialize_message(self._payload,self._cls)
        return getattr(self._decoded,name)


class RawImu(LazyMessage):
    """CDR1 sensor_msgs/Imu: preserve every numeric field without ROS object construction."""
    def __init__(self,payload):
        # Header is shared with the existing raw camera/cloud adapter.
        super().__init__(payload,None)
        n=struct.unpack_from('<I',payload,12)[0]
        if 16+n>len(payload) or payload[15+n]!=0:
            raise ValueError('Invalid IMU frame ID terminator')
        # CDR alignment is relative to the 4-byte encapsulation header.
        pos=4+((12+n+7)&~7)
        if len(payload)<pos+37*8:
            raise ValueError('Truncated sensor_msgs/Imu')
        v=struct.unpack_from('<37d',payload,pos)
        self.orientation=SimpleNamespace(x=v[0],y=v[1],z=v[2],w=v[3])
        self.orientation_covariance=v[4:13]
        self.angular_velocity=SimpleNamespace(x=v[13],y=v[14],z=v[15])
        self.angular_velocity_covariance=v[16:25]
        self.linear_acceleration=SimpleNamespace(x=v[25],y=v[26],z=v[27])
        self.linear_acceleration_covariance=v[28:37]

    def __getattr__(self,name):
        raise AttributeError(name)
