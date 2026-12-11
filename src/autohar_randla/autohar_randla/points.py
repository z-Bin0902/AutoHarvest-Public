"""Preserve source cloud records and append independently inferred semantics."""
from array import array
from copy import deepcopy
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from autohar_lidar_camera_preview.projection import decode_point_cloud

UNKNOWN = 65535
# 0 invalid/range; 1 inferred; 2 machine self-mask; 3 unprocessed; 4 low confidence.
STATUS_NAMES = {0: "invalid_or_out_of_range", 1: "inferred", 2: "machine_self_mask",
                3: "not_processed", 4: "low_confidence"}


def decode(message):
    xyz, _ = decode_point_cloud(message.data, message.fields, message.point_step,
                               message.row_step, message.width, message.height,
                               message.is_bigendian)
    return xyz


def append_semantics(message, labels, confidence, status, palette):
    n = message.width * message.height
    if any(len(x) != n for x in (labels, confidence, status)):
        raise ValueError("semantic arrays must match every original point")
    names = {f.name for f in message.fields}
    extra = {"semantic_label", "semantic_status", "semantic_confidence", "rgb"}
    if names & extra:
        raise ValueError("source already contains reserved semantic/rgb fields")
    if message.row_step < message.width * message.point_step or len(message.data) < message.row_step * message.height:
        raise ValueError("invalid source cloud layout")
    base, stride = message.point_step, message.point_step + 12
    original = np.ndarray((message.height, message.width, base), dtype=np.uint8,
                          buffer=message.data, strides=(message.row_step, base, 1))
    output = np.zeros((message.height, message.width, stride), dtype=np.uint8)
    output[:, :, :base] = original
    endian = ">" if message.is_bigendian else "<"
    dtype = np.dtype({"names": ["label", "status", "confidence", "rgb"],
                      "formats": [endian+"u2", "u1", endian+"f4", endian+"u4"],
                      "offsets": [base, base+2, base+4, base+8], "itemsize": stride})
    records = output.reshape(-1).view(dtype).reshape(-1)
    records["label"], records["status"], records["confidence"] = labels, status, confidence
    colors = np.full((n, 3), 90, dtype=np.uint32)
    good = labels != UNKNOWN
    if np.any(labels[good] >= len(palette)):
        raise ValueError("label outside class table")
    colors[good] = np.asarray(palette, dtype=np.uint32)[labels[good]]
    records["rgb"] = (colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]
    result = PointCloud2()
    result.header = deepcopy(message.header)
    result.height, result.width = message.height, message.width
    result.is_bigendian, result.is_dense = message.is_bigendian, message.is_dense
    result.point_step, result.row_step = stride, stride * message.width
    result.fields = deepcopy(message.fields) + [
        PointField(name="semantic_label", offset=base, datatype=PointField.UINT16, count=1),
        PointField(name="semantic_status", offset=base+2, datatype=PointField.UINT8, count=1),
        PointField(name="semantic_confidence", offset=base+4, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=base+8, datatype=PointField.FLOAT32, count=1)]
    result.data = array("B", output.tobytes())
    return result
