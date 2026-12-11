"""Check raw IMU decoding against ROS serialization, including CDR alignment."""
import struct
import numpy as np
import pytest
from sensor_msgs.msg import Imu
from rclpy.serialization import serialize_message, deserialize_message
from raw_messages import RawImu


def compare(a,b):
    assert (a.header.stamp.sec,a.header.stamp.nanosec,a.header.frame_id)==(
        b.header.stamp.sec,b.header.stamp.nanosec,b.header.frame_id)
    for field,axes in [('orientation','xyzw'),('angular_velocity','xyz'),('linear_acceleration','xyz')]:
        np.testing.assert_array_equal([getattr(getattr(a,field),c) for c in axes],
                                      [getattr(getattr(b,field),c) for c in axes])
    for field in ['orientation_covariance','angular_velocity_covariance','linear_acceleration_covariance']:
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))


@pytest.mark.parametrize('frame',['','x','imu','abcd','imu_link','x'*9,'x'*15,'x'*16,'x'*31,'惯导_frame'])
def test_all_numeric_fields_and_header_alignment(frame):
    msg=Imu();msg.header.stamp.sec=1791862377;msg.header.stamp.nanosec=999999999;msg.header.frame_id=frame
    rng=np.random.default_rng(73)
    for field,axes in [('orientation','xyzw'),('angular_velocity','xyz'),('linear_acceleration','xyz')]:
        for c in axes:setattr(getattr(msg,field),c,float(rng.normal()))
    for field in ['orientation_covariance','angular_velocity_covariance','linear_acceleration_covariance']:
        setattr(msg,field,rng.normal(size=9).tolist())
    msg.orientation_covariance[0]=-1.
    raw=serialize_message(msg)
    compare(RawImu(raw),deserialize_message(raw,Imu))


def test_invalid_or_truncated_payloads_fail_closed():
    raw=serialize_message(Imu())
    for bad in [b'',raw[:8],raw[:-1],b'\x00\x00'+raw[2:]]:
        with pytest.raises((ValueError,struct.error)):RawImu(bad)
    bad=bytearray(raw);bad[16]=1
    with pytest.raises(ValueError):RawImu(bytes(bad))
