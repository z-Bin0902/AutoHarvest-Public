#!/usr/bin/env python3
"""LLA + heading -> fixed-ENU pose: the "LLA->ENU + heading normalize" box.

Consumes the DEVICE interface (/gnss/fix + /gnss/heading -- from gnss_sim in
sim, from the real parser node on the vehicle), pairs fix & heading by stamp
(<= sync_slop), and publishes /gnss/pose_enu (PoseWithCovarianceStamped,
frame_id map). The position refers to the RECEIVER REFERENCE POINT: the real
device lever-arm compensates in-receiver to the vehicle reference == URDF
gps_link (fixed TF to base_link) -- the backend ties the factor at gps_link,
no antenna lever-arm factor needed.

PAIRING: a fix may arrive BEFORE its same-epoch heading (both published
back-to-back). Fixes are queued and wait up to max_wait for their heading;
only then do they fall back to a yaw-less pose (covariance yaw = 1e6).

gt_check:=true (sim only): also subscribes ground truth and logs the ENU
error every log_period -- a live round-trip test of datum, signs and install
angle through the shared gnss_parser conventions.
"""

import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix
from tf2_ros import Buffer, TransformListener

from pkg_harvester_localization.gnss_parser import lla_to_enu


def _quat_rot(q, v):
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R @ np.asarray(v)


class GnssToEnu(Node):

    def __init__(self):
        super().__init__('gnss_to_enu')
        p = self.declare_parameter
        p('fix_topic', '/gnss/fix')
        p('heading_topic', '/gnss/heading')
        p('out_topic', '/gnss/pose_enu')
        p('frame_id', 'map')
        p('datum_lat', 35.6762)
        p('datum_lon', 139.6503)
        p('datum_alt', 40.0)
        p('sync_slop', 0.06)
        p('max_wait', 0.3)               # s a fix may wait for its heading
        p('gt_check', False)
        p('gt_topic', '/ground_truth/odom')
        p('base_frame', 'base_link')
        p('reference_frame', 'gps_link')           # for gt_check only
        p('reference_offset_xyz', [1.433, 0.0, 1.8])   # TF fallback
        p('log_period', 5.0)

        g = lambda name: self.get_parameter(name).value
        self.datum = (float(g('datum_lat')), float(g('datum_lon')),
                      float(g('datum_alt')))
        self.frame_id = str(g('frame_id'))
        self.slop = float(g('sync_slop'))
        self.max_wait = float(g('max_wait'))
        self.base_frame = str(g('base_frame'))
        self.ref_frame = str(g('reference_frame'))
        self.ref_fallback = [float(v) for v in g('reference_offset_xyz')]
        self.ref = None
        self.fix_buf = deque(maxlen=32)   # unpaired fixes waiting for heading
        self.hdg_buf = deque(maxlen=50)
        self.gt_buf = deque(maxlen=200)
        self.n_pub = 0
        self.n_unmatched = 0
        self.err_sq = 0.0
        self.n_err = 0
        self.err_last = float('nan')
        self.pub = self.create_publisher(PoseWithCovarianceStamped,
                                         str(g('out_topic')), 10)
        self.create_subscription(Imu, str(g('heading_topic')), self._on_hdg, 20)
        self.create_subscription(NavSatFix, str(g('fix_topic')), self._on_fix, 20)
        if bool(g('gt_check')):
            self.tf_buf = Buffer()
            self.tf_listener = TransformListener(self.tf_buf, self)
            self._tf_tries = 0
            self._tf_timer = self.create_timer(1.0, self._try_ref)
            self.create_subscription(Odometry, str(g('gt_topic')), self._on_gt, 50)
        self.create_timer(float(g('log_period')), self._log)
        self.get_logger().info(
            f'datum=({self.datum[0]:.6f},{self.datum[1]:.6f},{self.datum[2]:.1f}) '
            f'-> {str(g("out_topic"))} frame={self.frame_id} '
            f'gt_check={bool(g("gt_check"))}')

    def _try_ref(self):
        if self.ref is not None:
            return
        try:
            tr = self.tf_buf.lookup_transform(self.base_frame, self.ref_frame,
                                              rclpy.time.Time())
            t = tr.transform.translation
            self.ref = np.array([t.x, t.y, t.z])
            self.get_logger().info(
                f'gt_check reference {self.ref_frame}: ({t.x:.3f},{t.y:.3f},{t.z:.3f})')
            self._tf_timer.cancel()
        except Exception:
            self._tf_tries += 1
            if self._tf_tries >= 20:
                self.ref = np.array(self.ref_fallback)
                self.get_logger().warn(
                    f'TF {self.base_frame}->{self.ref_frame} unavailable, '
                    f'fallback {self.ref_fallback}')
                self._tf_timer.cancel()

    @staticmethod
    def _t(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def _on_hdg(self, msg):
        self.hdg_buf.append((self._t(msg.header.stamp), msg))
        self._drain()

    def _on_fix(self, msg):
        self.fix_buf.append(msg)
        self._drain()

    def _on_gt(self, msg):
        pp = msg.pose.pose.position
        self.gt_buf.append((self._t(msg.header.stamp),
                            np.array([pp.x, pp.y, pp.z]),
                            msg.pose.pose.orientation))

    def _drain(self):
        """Publish every queued fix that has its heading (or timed out)."""
        while self.fix_buf:
            fix = self.fix_buf[0]
            t = self._t(fix.header.stamp)
            hdg = None
            if self.hdg_buf:
                th, cand = min(self.hdg_buf, key=lambda s: abs(s[0] - t))
                if abs(th - t) <= self.slop:
                    hdg = cand
            if hdg is None:
                newest = self.hdg_buf[-1][0] if self.hdg_buf else float('-inf')
                if newest - t <= self.max_wait and len(self.fix_buf) < 30:
                    return          # wait: the matching heading may still come
                self.n_unmatched += 1
            self.fix_buf.popleft()
            self._publish(fix, hdg, t)

    def _publish(self, fix, hdg, t):
        e, n, u = lla_to_enu(fix.latitude, fix.longitude, fix.altitude, self.datum)
        out = PoseWithCovarianceStamped()
        out.header.stamp = fix.header.stamp
        out.header.frame_id = self.frame_id
        out.pose.pose.position.x = e
        out.pose.pose.position.y = n
        out.pose.pose.position.z = u
        cov = out.pose.covariance
        cov[0] = fix.position_covariance[0]
        cov[7] = fix.position_covariance[4]
        cov[14] = fix.position_covariance[8]
        if hdg is not None:
            out.pose.pose.orientation = hdg.orientation
            cov[21] = hdg.orientation_covariance[0]
            cov[28] = hdg.orientation_covariance[4]
            cov[35] = hdg.orientation_covariance[8]
        else:
            out.pose.pose.orientation.w = 1.0
            cov[21] = cov[28] = cov[35] = 1.0e6      # yaw unknown this epoch
        self.pub.publish(out)
        self.n_pub += 1

        if self.gt_buf and self.ref is not None:
            tg, p, q = min(self.gt_buf, key=lambda s: abs(s[0] - t))
            if abs(tg - t) <= 0.1:
                ref = p + _quat_rot(q, self.ref)
                err = math.hypot(e - ref[0], n - ref[1])
                self.err_last = err
                self.err_sq += err * err
                self.n_err += 1

    def _log(self):
        if self.n_pub == 0:
            self.get_logger().info('no fixes converted yet')
            return
        line = f'poses {self.n_pub} (yaw-unmatched {self.n_unmatched})'
        if self.n_err > 0:
            rmse = math.sqrt(self.err_sq / self.n_err)
            line += f' | gt err {self.err_last:.3f} m (RMSE {rmse:.3f} m)'
        self.get_logger().info(line)


def main(args=None):
    rclpy.init(args=args)
    node = GnssToEnu()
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
