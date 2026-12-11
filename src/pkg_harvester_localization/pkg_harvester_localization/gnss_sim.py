#!/usr/bin/env python3
"""Synthetic dual-antenna GNSS from Gazebo ground truth (10 Hz).

Replicates the REAL device's OUTPUT interface (filtered lat/lon + true
heading), not the receiver internals:
  /gnss/fix        sensor_msgs/NavSatFix  position of the RECEIVER REFERENCE
                   POINT (real device lever-arm compensates in-receiver to the
                   vehicle reference == URDF gps_link; taken from TF
                   base_link->gps_link here), cov by mode
  /gnss/heading    sensor_msgs/Imu        orientation = base yaw in ENU +
                                          yaw variance (roll/pitch marked huge)
  /diagnostics     DiagnosticArray        mode / validity / latency

Per sample: GT base pose -> reference point -> ENU->LLA (fixed datum)
-> NovAtel-style heading = wrap360(90 - yaw_enu_deg - baseline_yaw_in_base)
-> noise + state -> normalized BACK to ENU through the SAME gnss_parser
conventions the real parser uses, so signs and the install angle are
exercised end-to-end. REAL RIG install: baseline = forward rotated 90 deg CW
-> baseline_yaw_in_base_deg = -90 (default).

Fault injection at runtime (dynamic params):
    ros2 param set /gnss_sim mode float          # fixed | float | outage
    ros2 param set /gnss_sim pos_valid false     # heading-only
    ros2 param set /gnss_sim heading_valid false # position-only
    ros2 param set /gnss_sim jump_east_m 1.5     # step jump
    ros2 param set /gnss_sim latency 0.2
"""

import math
import random
from collections import deque

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from tf2_ros import Buffer, TransformListener

from pkg_harvester_localization.gnss_parser import (
    RIG_BASELINE_YAW_IN_BASE_DEG, enu_to_lla, heading_from_yaw_enu, wrap_360,
    yaw_enu_from_heading)

_DYNAMIC = ('mode', 'pos_valid', 'heading_valid', 'jump_east_m',
            'jump_north_m', 'latency')


def _quat_rot(q, v):
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R @ np.asarray(v)


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _stamp(t):
    st = TimeMsg()
    st.sec = int(t)
    st.nanosec = int(round((t - int(t)) * 1e9))
    return st


class GnssSim(Node):

    def __init__(self):
        super().__init__('gnss_sim')
        p = self.declare_parameter
        p('gt_topic', '/ground_truth/odom')
        p('rate', 10.0)
        p('datum_lat', 35.6762)          # match world spherical_coordinates
        p('datum_lon', 139.6503)
        p('datum_alt', 40.0)
        p('base_frame', 'base_link')
        p('reference_frame', 'gps_link')           # RMC-compensated point
        p('reference_offset_xyz', [1.433, 0.0, 1.8])   # TF fallback
        p('baseline_yaw_in_base_deg', RIG_BASELINE_YAW_IN_BASE_DEG)
        p('baseline_length', 0.9338)
        p('position_sigma_fixed', 0.03)
        p('position_sigma_float', 0.30)
        p('heading_sigma_fixed_deg', 0.23)
        p('heading_sigma_float_deg', 1.5)
        p('latency', 0.05)
        p('mode', 'fixed')               # fixed | float | outage
        p('pos_valid', True)
        p('heading_valid', True)
        p('jump_east_m', 0.0)
        p('jump_north_m', 0.0)
        p('seed', 42)

        g = lambda name: self.get_parameter(name).value
        self.datum = (float(g('datum_lat')), float(g('datum_lon')),
                      float(g('datum_alt')))
        self.base_frame = str(g('base_frame'))
        self.ref_frame = str(g('reference_frame'))
        self.ref_fallback = [float(v) for v in g('reference_offset_xyz')]
        self.ref = None
        self.baseline_yaw = float(g('baseline_yaw_in_base_deg'))
        self.baseline_len = float(g('baseline_length'))
        self.sig_pos = {'fixed': float(g('position_sigma_fixed')),
                        'float': float(g('position_sigma_float'))}
        self.sig_hdg = {'fixed': float(g('heading_sigma_fixed_deg')),
                        'float': float(g('heading_sigma_float_deg'))}
        self.mode = str(g('mode'))
        self.pos_valid = bool(g('pos_valid'))
        self.heading_valid = bool(g('heading_valid'))
        self.jump_e = float(g('jump_east_m'))
        self.jump_n = float(g('jump_north_m'))
        self.latency = float(g('latency'))
        self.rng = random.Random(int(g('seed')))

        self.buf = deque(maxlen=100)     # (t, p(np3), q)
        self.n_pub = 0
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self._tf_tries = 0
        self._tf_timer = self.create_timer(1.0, self._try_ref)
        self.add_on_set_parameters_callback(self._on_params)
        self.create_subscription(Odometry, str(g('gt_topic')), self._on_gt, 50)
        self.pub_fix = self.create_publisher(NavSatFix, '/gnss/fix', 10)
        self.pub_hdg = self.create_publisher(Imu, '/gnss/heading', 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.create_timer(1.0 / float(g('rate')), self._tick)
        self.get_logger().info(
            f'datum=({self.datum[0]:.6f},{self.datum[1]:.6f},{self.datum[2]:.1f}) '
            f'ref_frame={self.ref_frame} baseline_yaw={self.baseline_yaw} deg '
            f'mode={self.mode} latency={self.latency}s')

    def _try_ref(self):
        if self.ref is not None:
            return
        try:
            tr = self.tf_buf.lookup_transform(self.base_frame, self.ref_frame,
                                              rclpy.time.Time())
            t = tr.transform.translation
            self.ref = np.array([t.x, t.y, t.z])
            self.get_logger().info(
                f'reference point {self.ref_frame} in {self.base_frame}: '
                f'({t.x:.3f},{t.y:.3f},{t.z:.3f})')
            self._tf_timer.cancel()
        except Exception:
            self._tf_tries += 1
            if self._tf_tries >= 20:
                self.ref = np.array(self.ref_fallback)
                self.get_logger().warn(
                    f'TF {self.base_frame}->{self.ref_frame} unavailable, '
                    f'fallback offset {self.ref_fallback}')
                self._tf_timer.cancel()

    def _on_params(self, params):
        for prm in params:
            if prm.name in _DYNAMIC:
                if prm.name == 'mode':
                    if prm.value not in ('fixed', 'float', 'outage'):
                        return SetParametersResult(
                            successful=False, reason='mode: fixed|float|outage')
                    self.mode = prm.value
                elif prm.name == 'pos_valid':
                    self.pos_valid = bool(prm.value)
                elif prm.name == 'heading_valid':
                    self.heading_valid = bool(prm.value)
                elif prm.name == 'jump_east_m':
                    self.jump_e = float(prm.value)
                elif prm.name == 'jump_north_m':
                    self.jump_n = float(prm.value)
                elif prm.name == 'latency':
                    self.latency = float(prm.value)
                self.get_logger().warn(f'param {prm.name} -> {prm.value}')
        return SetParametersResult(successful=True)

    def _on_gt(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pp = msg.pose.pose.position
        self.buf.append((t, np.array([pp.x, pp.y, pp.z]), msg.pose.pose.orientation))

    def _tick(self):
        if not self.buf or self.ref is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        target = now - self.latency
        t, p, q = min(self.buf, key=lambda s: abs(s[0] - target))
        if abs(t - target) > 0.25:
            return
        outage = (self.mode == 'outage')
        self._diag(outage)
        if outage:
            return
        stamp = _stamp(t)
        ref = p + _quat_rot(q, self.ref)

        if self.pos_valid:
            sig = self.sig_pos.get(self.mode, self.sig_pos['float'])
            e = ref[0] + self.rng.gauss(0.0, sig) + self.jump_e
            n = ref[1] + self.rng.gauss(0.0, sig) + self.jump_n
            u = ref[2] + self.rng.gauss(0.0, 2.0 * sig)
            lat, lon, alt = enu_to_lla(e, n, u, self.datum)
            fix = NavSatFix()
            fix.header.stamp = stamp
            fix.header.frame_id = self.ref_frame
            fix.status.status = NavSatStatus.STATUS_FIX
            fix.status.service = NavSatStatus.SERVICE_GPS
            fix.latitude = lat
            fix.longitude = lon
            fix.altitude = alt
            fix.position_covariance = [sig * sig, 0.0, 0.0,
                                       0.0, sig * sig, 0.0,
                                       0.0, 0.0, 4.0 * sig * sig]
            fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
            self.pub_fix.publish(fix)

        if self.heading_valid:
            sig_deg = self.sig_hdg.get(self.mode, self.sig_hdg['float'])
            # device-style heading (install angle in), noise, then normalize
            # back through the SHARED convention -- exercises the sign path
            hdg = heading_from_yaw_enu(_yaw(q), self.baseline_yaw)
            hdg_noisy = wrap_360(hdg + self.rng.gauss(0.0, sig_deg))
            yaw_out = yaw_enu_from_heading(hdg_noisy, self.baseline_yaw)
            imu = Imu()
            imu.header.stamp = stamp
            imu.header.frame_id = 'base_link'
            imu.orientation.z = math.sin(yaw_out / 2.0)
            imu.orientation.w = math.cos(yaw_out / 2.0)
            var = math.radians(sig_deg) ** 2
            imu.orientation_covariance = [1.0e6, 0.0, 0.0,
                                          0.0, 1.0e6, 0.0,
                                          0.0, 0.0, var]
            imu.angular_velocity_covariance[0] = -1.0
            imu.linear_acceleration_covariance[0] = -1.0
            self.pub_hdg.publish(imu)
        self.n_pub += 1

    def _diag(self, outage):
        da = DiagnosticArray()
        da.header.stamp = self.get_clock().now().to_msg()
        st = DiagnosticStatus()
        st.name = 'gnss_sim'
        st.hardware_id = 'sim'
        if outage or not (self.pos_valid or self.heading_valid):
            st.level = DiagnosticStatus.ERROR
        elif self.mode == 'float' or not (self.pos_valid and self.heading_valid):
            st.level = DiagnosticStatus.WARN
        else:
            st.level = DiagnosticStatus.OK
        st.message = self.mode
        st.values = [
            KeyValue(key='mode', value=self.mode),
            KeyValue(key='pos_valid', value=str(self.pos_valid)),
            KeyValue(key='heading_valid', value=str(self.heading_valid)),
            KeyValue(key='latency', value=f'{self.latency:.3f}'),
            KeyValue(key='jump_en', value=f'({self.jump_e:.2f},{self.jump_n:.2f})'),
            KeyValue(key='published', value=str(self.n_pub)),
        ]
        da.status = [st]
        self.pub_diag.publish(da)


def main(args=None):
    rclpy.init(args=args)
    node = GnssSim()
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
