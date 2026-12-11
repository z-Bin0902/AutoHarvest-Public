import numpy as np
from std_msgs.msg import Header
from autohar_segformer.node import image_message


def test_label_image_has_original_header_and_little_endian_uint16():
    header = Header()
    header.stamp.sec, header.stamp.nanosec = 123, 456
    header.frame_id = "camera_optical_link"
    message = image_message(np.array([[0, 149, 65535]], dtype=">u2"), "16UC1", header)
    assert message.header == header
    assert message.height == 1 and message.width == 3 and message.step == 6
    assert message.is_bigendian == 0
    assert bytes(message.data) == b"\x00\x00\x95\x00\xff\xff"
    header.stamp.sec = 999
    assert message.header.stamp.sec == 123


def test_confidence_image_keeps_float_values_and_not_a_color_encoding():
    header = Header()
    values = np.array([[.125, .75]], dtype=np.float32)
    message = image_message(values, "32FC1", header)
    assert message.encoding == "32FC1" and message.step == 8
    np.testing.assert_array_equal(np.frombuffer(message.data, dtype="<f4"), values.ravel())
