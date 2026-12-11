#!/usr/bin/env python3
"""Simulated GNSS-INS (组合导航) for the Point-LIO + GPS fusion stack.

A real integrated-navigation unit (GNSS + INS) outputs an ABSOLUTE, globally
referenced pose directly: latitude/longitude (with its own lever-arm
compensation to the vehicle frame) AND a true heading. This node fakes exactly
that interface from the Gazebo ground-truth pose, so pkg_harvester_fusion can
be developed/validated in sim, then swapped to the real driver with NO change
to the fusion node.

Published (real-device-parity interface):
  /gnss/fix      sensor_msgs/NavSatFix  -- lat/lon/alt (+ diagonal covariance),
                 referenced at base_link (combo unit compensates its lever arm),
                 derived from /ground_truth/odom via a fixed datum.
  /gnss/heading  sensor_msgs/Imu        -- absolute ENU heading as orientation
                 (yaw only; roll/pitch flagged invalid via huge covariance).

Ground truth is in the Gazebo world frame, whose origin == the world
<spherical_coordinates> datum (heading_deg=0 => world +X=East, +Y=North = ENU).
So gt position IS the ENU offset from the datum; we add realistic noise and
convert ENU->LLA (WGS84 via ECEF), the exact inverse of what the fusion node
does (LLA->ENU) so the round-trip is self-consistent.

Params:
  datum_lat/lon/alt   geodetic origin (default = worlds/*.sdf spherical_coordinates)
  rate                publish rate [Hz]            (default 15)
  pos_sigma           horizontal 1-sigma [m]       (default 0.05, RTK-grade)
  pos_sigma_z         vertical 1-sigma [m]         (default 0.10)
  heading_sigma_deg   heading 1-sigma [deg]        (default 0.2)
  blackout            stop publishing (GNSS-outage test); settable at runtime:
                          ros2 param set /gnss_ins_sim blackout true
  gt_topic            ground-truth odom in         (default /ground_truth/odom)
  frame_id            fix/heading frame            (default base_link)
  seed                RNG seed for repeatable noise (default 0)

Validate:
  ros2 run pkg_harvester_simulation gnss_ins_sim.py --ros-args -p use_sim_time:=true
  ros2 topic echo /gnss/fix
  ros2 topic hz /gnss/fix /gnss/heading
"""
import math
import random

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus

# ---- WGS84 ----
_A = 6378137.0
_F = 1.0 / 298.257223563
_B = _A * (1.0 - _F)
_E2 = _F * (2.0 - _F)
_EP2 = (_A * _A - _B * _B) / (_B * _B)


def _geodetic_to_ecef(lat, lon, h):
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    n = _A / math.sqrt(1.0 - _E2 * sl * sl)
    return ((n + h) * cl * co, (n + h) * cl * so, (n * (1.0 - _E2) + h) * sl)


def _enu_to_ecef(e, n, u, lat0, lon0, x0, y0, z0):
    sl, cl = math.sin(lat0), math.cos(lat0)
    so, co = math.sin(lon0), math.cos(lon0)
    dx = -so * e - sl * co * n + cl * co * u
    dy = co * e - sl * so * n + cl * so * u
    dz = cl * n + sl * u
    return (x0 + dx, y0 + dy, z0 + dz)


def _ecef_to_geodetic(x, y, z):
    # Bowring's method (accurate for near-surface points)
    p = math.hypot(x, y)
    lon = math.atan2(y, x)
    th = math.atan2(z * _A, p * _B)
    st, ct = math.sin(th), math.cos(th)
    lat = math.atan2(z + _EP2 * _B * st ** 3, p - _E2 * _A * ct ** 3)
    sl = math.sin(lat)
    n = _A / math.sqrt(1.0 - _E2 * sl * sl)
    h = p / math.cos(lat) - n
    return (lat, lon, h)


def _yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GnssInsSim(Node):
    def __init__(self):
        super().__init__("gnss_ins_sim")
        self.lat0 = math.radians(float(self.declare_parameter("datum_lat", 35.6762).value))
        self.lon0 = math.radians(float(self.declare_parameter("datum_lon", 139.6503).value))
        self.alt0 = float(self.declare_parameter("datum_alt", 40.0).value)
        rate = float(self.declare_parameter("rate", 15.0).value)
        self.pos_sigma = float(self.declare_parameter("pos_sigma", 0.05).value)
        self.pos_sigma_z = float(self.declare_parameter("pos_sigma_z", 0.10).value)
        self.hdg_sigma = math.radians(float(self.declare_parameter("heading_sigma_deg", 0.2).value))
        self.declare_parameter("blackout", False)
        gt_topic = self.declare_parameter("gt_topic", "/ground_truth/odom").value
        self.frame_id = self.declare_parameter("frame_id", "base_link").value
        self.rng = random.Random(int(self.declare_parameter("seed", 0).value))

        self.x0, self.y0, self.z0 = _geodetic_to_ecef(self.lat0, self.lon0, self.alt0)
        self.gt = None

        self.pub_fix = self.create_publisher(NavSatFix, "/gnss/fix", 10)
        self.pub_hdg = self.create_publisher(Imu, "/gnss/heading", 10)
        self.create_subscription(Odometry, gt_topic, self._on_gt, 10)
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            "gnss_ins_sim: /gnss/fix + /gnss/heading from %s; datum=(%.6f, %.6f); "
            "pos_sigma=%.3fm hdg_sigma=%.2fdeg rate=%.1fHz"
            % (gt_topic, math.degrees(self.lat0), math.degrees(self.lon0),
               self.pos_sigma, math.degrees(self.hdg_sigma), rate))

    def _on_gt(self, msg):
        self.gt = msg

    def _tick(self):
        if self.gt is None:
            return
        if bool(self.get_parameter("blackout").value):
            return  # GNSS outage: fusion must coast on Point-LIO odometry

        p = self.gt.pose.pose.position
        # gt world pose == ENU offset from datum (heading_deg=0 world)
        e = p.x + self.rng.gauss(0.0, self.pos_sigma)
        n = p.y + self.rng.gauss(0.0, self.pos_sigma)
        u = p.z + self.rng.gauss(0.0, self.pos_sigma_z)
        ex, ey, ez = _enu_to_ecef(e, n, u, self.lat0, self.lon0, self.x0, self.y0, self.z0)
        lat, lon, h = _ecef_to_geodetic(ex, ey, ez)

        stamp = self.get_clock().now().to_msg()

        fix = NavSatFix()
        fix.header.stamp = stamp
        fix.header.frame_id = self.frame_id
        fix.status.status = NavSatStatus.STATUS_GBAS_FIX   # RTK-like fix quality
        fix.status.service = NavSatStatus.SERVICE_GPS
        fix.latitude = math.degrees(lat)
        fix.longitude = math.degrees(lon)
        fix.altitude = h
        s2 = self.pos_sigma * self.pos_sigma
        sz2 = self.pos_sigma_z * self.pos_sigma_z
        fix.position_covariance = [s2, 0.0, 0.0, 0.0, s2, 0.0, 0.0, 0.0, sz2]
        fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub_fix.publish(fix)

        yaw = _yaw_of(self.gt.pose.pose.orientation) + self.rng.gauss(0.0, self.hdg_sigma)
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.frame_id
        imu.orientation.z = math.sin(yaw * 0.5)
        imu.orientation.w = math.cos(yaw * 0.5)
        hs2 = self.hdg_sigma * self.hdg_sigma
        # yaw valid; roll/pitch unknown (huge variance). First elem >= 0 => orientation present.
        imu.orientation_covariance = [1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, hs2]
        imu.angular_velocity_covariance = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        imu.linear_acceleration_covariance = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.pub_hdg.publish(imu)


def main():
    rclpy.init()
    node = GnssInsSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
