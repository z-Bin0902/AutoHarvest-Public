#!/usr/bin/env python3
"""Point-cloud adapter: gz gpu_lidar PointCloud2 -> Point-LIO velodyne format.

Ignition Fortress gpu_lidar renders the WHOLE scan in one instant (at
header.stamp) and the bridged cloud (/scan/points) carries no per-point time,
while Point-LIO's velodyne pipeline (preprocess.cpp velodyne_handler) expects
per point:
    x y z intensity (float32), time (float32), ring (uint16)
and enables per-point offsets only when the LAST point's time > 0.

Point-LIO groups points by EQUAL timestamps (time_compressing) and does one
stacked measurement update per group. All-equal stamps therefore collapse a
scan into ONE ~3.7k-point group -> a huge stacked update -> compute blowup
(observed 0.36 Hz on Jetson Orin). So BOTH modes here emit an azimuth-ordered
timeline with per-azimuth-grouped stamps (points at the same azimuth, i.e.
across rings, share a timestamp -- same as a real Velodyne VLP-16); they
differ only in the time SPREAD:

  zero : spread = zero_spread (default 1 ms). Physically ~instantaneous:
         residual de-skew error <= ego-motion in 1 ms (~1.5 mm @ 1.5 m/s).
         DEFAULT -- quantitative phase-1 baseline.
  spin : spread = scan_period (default 0.1 s), like a real rotating lidar.
         Pipeline stress test only: the sim cloud has NO real motion skew, so
         de-skewing it introduces up to the ego-motion within one scan
         (~0.15 m @ 1.5 m/s).

In both modes the output header is shifted BACK by the spread so the scan
END (header.stamp + max(time), which is what Point-LIO uses as the scan
epoch) stays on the true gz capture instant. Points are stable-sorted by the
synthetic time.

MONOTONICITY GUARD: Point-LIO hard-fails on backward lidar time ("lidar loop
back, clear buffer" -> repeated resets -> divergence). Stale samples can leak
in from residual processes / FastDDS shared-memory segments of a PREVIOUS
run (clean with pkill + rm /dev/shm/fastrtps_* + ros2 daemon stop). This
node drops any cloud whose OUTPUT stamp would not be strictly newer than the
last published one and logs the drop count.

Numpy-vectorized: 16 x 1024 @ 10 Hz costs a few ms per cloud in python.
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField

_PF_TO_NP = {
    PointField.INT8: 'i1', PointField.UINT8: 'u1',
    PointField.INT16: 'i2', PointField.UINT16: 'u2',
    PointField.INT32: 'i4', PointField.UINT32: 'u4',
    PointField.FLOAT32: 'f4', PointField.FLOAT64: 'f8',
}

# velodyne_ros::Point layout expected by Point-LIO (pcl maps by field NAME)
OUT_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                      ('intensity', '<f4'), ('time', '<f4'), ('ring', '<u2')])

NS_PER_S = 1_000_000_000


def _out_fields():
    fields = []
    for name in OUT_DTYPE.names:
        offset = OUT_DTYPE.fields[name][1]
        datatype = PointField.UINT16 if name == 'ring' else PointField.FLOAT32
        fields.append(PointField(name=name, offset=offset, datatype=datatype, count=1))
    return fields


class CloudAdapter(Node):

    def __init__(self):
        super().__init__('cloud_adapter')
        self.declare_parameter('input_topic', '/scan/points')
        self.declare_parameter('output_topic', '/points_lio')
        self.declare_parameter('scan_period', 0.1)
        self.declare_parameter('time_mode', 'zero')       # zero | spin
        self.declare_parameter('zero_spread', 0.001)      # s, micro-timeline
        self.declare_parameter('num_rings', 16)
        self.declare_parameter('vfov_min_deg', -15.0)
        self.declare_parameter('vfov_max_deg', 15.0)

        self.scan_period = float(self.get_parameter('scan_period').value)
        self.time_mode = str(self.get_parameter('time_mode').value)
        self.zero_spread = float(self.get_parameter('zero_spread').value)
        self.num_rings = int(self.get_parameter('num_rings').value)
        self.vfov_min = math.radians(float(self.get_parameter('vfov_min_deg').value))
        self.vfov_max = math.radians(float(self.get_parameter('vfov_max_deg').value))
        if self.time_mode not in ('zero', 'spin'):
            self.get_logger().warn(f"unknown time_mode '{self.time_mode}', using 'zero'")
            self.time_mode = 'zero'
        self.spread = self.scan_period if self.time_mode == 'spin' else self.zero_spread

        in_topic = str(self.get_parameter('input_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)
        self._fields = _out_fields()
        self._logged_first = False
        self._last_pub_ns = -1
        self._n_nonmono = 0
        self._pub = self.create_publisher(PointCloud2, out_topic, qos_profile_sensor_data)
        self._sub = self.create_subscription(PointCloud2, in_topic, self._on_cloud,
                                             qos_profile_sensor_data)
        self.get_logger().info(
            f'{in_topic} -> {out_topic}  time_mode={self.time_mode} '
            f'(time spread {self.spread * 1000:.1f} ms) rings={self.num_rings}')

    def _on_cloud(self, msg: PointCloud2):
        n = msg.width * msg.height
        if n == 0:
            return
        stamp_ns = msg.header.stamp.sec * NS_PER_S + msg.header.stamp.nanosec
        spread_ns = int(self.spread * 1e9)
        if stamp_ns < spread_ns:
            # cannot back-shift the header below t=0 this early in sim time
            return
        pub_ns = stamp_ns - spread_ns
        if pub_ns <= self._last_pub_ns:
            # backward/duplicate stamp: stale sample leakage or a second
            # publisher on the input topic. Dropping protects Point-LIO from
            # "lidar loop back" resets.
            self._n_nonmono += 1
            self.get_logger().warn(
                f'non-monotonic input cloud DROPPED ({self._n_nonmono} so far): '
                f'in stamp {stamp_ns / 1e9:.3f}s <= last out '
                f'{self._last_pub_ns / 1e9:.3f}s. Stale residual processes / '
                f'/dev/shm/fastrtps_* from a previous run? Check: '
                f'ros2 topic info /scan/points (must be 1 publisher)',
                throttle_duration_sec=5.0)
            return

        names, formats, offsets = [], [], []
        for f in msg.fields:
            if f.datatype in _PF_TO_NP and f.count == 1:
                names.append(f.name)
                formats.append(_PF_TO_NP[f.datatype])
                offsets.append(f.offset)
        if not {'x', 'y', 'z'}.issubset(names):
            self.get_logger().error(f'input cloud lacks x/y/z, fields: {names}',
                                    throttle_duration_sec=10.0)
            return
        in_dtype = np.dtype({'names': names, 'formats': formats,
                             'offsets': offsets, 'itemsize': msg.point_step})
        arr = np.frombuffer(bytes(msg.data), dtype=in_dtype, count=n)

        x = np.asarray(arr['x'], dtype=np.float32)
        y = np.asarray(arr['y'], dtype=np.float32)
        z = np.asarray(arr['z'], dtype=np.float32)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        m = int(np.count_nonzero(finite))
        if m == 0:
            return

        out = np.empty(m, dtype=OUT_DTYPE)
        out['x'] = x[finite]
        out['y'] = y[finite]
        out['z'] = z[finite]
        if 'intensity' in names:
            out['intensity'] = np.asarray(arr['intensity'], dtype=np.float32)[finite]
        else:
            out['intensity'] = np.float32(100.0)
        if 'ring' in names:
            out['ring'] = np.asarray(arr['ring'])[finite].astype(np.uint16)
        else:
            elev = np.arctan2(out['z'], np.hypot(out['x'], out['y']))
            step = (self.vfov_max - self.vfov_min) / max(self.num_rings - 1, 1)
            ring = np.rint((elev - self.vfov_min) / step)
            out['ring'] = np.clip(ring, 0, self.num_rings - 1).astype(np.uint16)

        # azimuth timeline over `spread`, distinct per point after sorting
        az = np.arctan2(out['y'], out['x'])
        t = (az + np.pi) * (self.spread / (2.0 * np.pi))
        out['time'] = np.maximum(t, 1.0e-9).astype(np.float32)
        out = out[np.argsort(out['time'], kind='stable')]

        om = PointCloud2()
        om.header.frame_id = msg.header.frame_id
        om.header.stamp.sec = pub_ns // NS_PER_S
        om.header.stamp.nanosec = pub_ns % NS_PER_S
        om.height = 1
        om.width = m
        om.fields = self._fields
        om.is_bigendian = False
        om.point_step = OUT_DTYPE.itemsize
        om.row_step = OUT_DTYPE.itemsize * m
        om.is_dense = True
        om.data = out.tobytes()
        self._pub.publish(om)
        self._last_pub_ns = pub_ns

        if not self._logged_first:
            self._logged_first = True
            self.get_logger().info(
                f'first cloud: {n} pts in (fields: {",".join(names)}) -> {m} pts out')


def main(args=None):
    rclpy.init(args=args)
    node = CloudAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
