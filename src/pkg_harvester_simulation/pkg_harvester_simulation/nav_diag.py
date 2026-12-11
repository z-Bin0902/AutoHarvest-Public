#!/usr/bin/env python3
"""Attribute localization error using simulation ground truth.

Prints one line per second:

  v_wheel  wheel-odometry forward speed (what the controller believes)
  v_gt     true forward speed from Gazebo
  slip     v_wheel - v_gt  (positive = wheels spinning faster than the truck)
  odom_err |EKF pose - ground truth|   -> odometry-chain drift
  map_err  |map->base pose - ground truth|  -> what you SEE as "map drift"
  yaw_err  yaw(map->base) - yaw(ground truth), degrees, wrapped to [-180,180]

Interpretation:
  slip large            -> physics/acceleration problem (ramps, friction)
  odom_err grows fast   -> EKF / wheel-odom problem
  map_err >> odom-corrected residual -> map-source (SLAM / GPS) problem
  yaw_err ~ +/-180      -> localization heading is FLIPPED (GPS-primary "drives
                           backward" bug: the map is rotated ~180 deg, so the
                           reference path lands behind the robot). Fix the
                           localization heading (navsat datum), not the planner.
  yaw_err ~ 0 but still driving backward -> problem is in local_planner / MPPI,
                           not localization.
  all small but RViz wobbles -> display artifact, not localization

Works for BOTH map->odom sources (they all publish the map->base_footprint TF):
  * SLAM (slam.launch.py)          * ground truth (gt_localization.launch.py)
  * GPS-primary (gps_localization.launch.py + gz_sim global_ekf_tf:=true)

Run (alongside the full stack):
  ros2 run pkg_harvester_simulation nav_diag.py --ros-args -p use_sim_time:=true
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener


def _yaw(z, w):
    # planar yaw from a (z, w) quaternion (x, y ~ 0 on a flat field)
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


def _wrap_deg(rad):
    # wrap an angle (radians) to degrees in [-180, 180]
    return math.degrees(math.atan2(math.sin(rad), math.cos(rad)))


class NavDiag(Node):
    def __init__(self):
        super().__init__("nav_diag")
        self.gt = None
        self.ekf = None
        self.wheel = None
        self.create_subscription(Odometry, "/ground_truth/odom", self._cb_gt, 10)
        self.create_subscription(Odometry, "/odometry/filtered", self._cb_ekf, 10)
        self.create_subscription(
            Odometry, "/ackermann_steering_controller/odometry", self._cb_wheel, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0, self._report)
        self._header_done = False

    def _cb_gt(self, m):
        self.gt = m

    def _cb_ekf(self, m):
        self.ekf = m

    def _cb_wheel(self, m):
        self.wheel = m

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    def _report(self):
        if self.gt is None or self.wheel is None or self.ekf is None:
            missing = [n for n, v in (("ground_truth", self.gt),
                                      ("wheel_odom", self.wheel),
                                      ("ekf", self.ekf)) if v is None]
            print(f"waiting for: {', '.join(missing)}", flush=True)
            return
        if not self._header_done:
            print(f"{'v_wheel':>8} {'v_gt':>8} {'slip':>8} "
                  f"{'odom_err':>9} {'map_err':>8} {'yaw_err':>8}", flush=True)
            self._header_done = True

        v_wheel = self.wheel.twist.twist.linear.x
        v_gt = math.hypot(self.gt.twist.twist.linear.x,
                          self.gt.twist.twist.linear.y)
        v_gt = math.copysign(v_gt, v_wheel) if abs(v_wheel) > 0.02 else v_gt
        slip = v_wheel - v_gt

        gt_p = self.gt.pose.pose.position
        gt_q = self.gt.pose.pose.orientation
        gt_yaw = _yaw(gt_q.z, gt_q.w)
        odom_err = self._dist(self.ekf.pose.pose.position, gt_p)

        map_err = float("nan")
        yaw_err = float("nan")
        try:
            t = self.tf_buffer.lookup_transform(
                "map", "base_footprint", rclpy.time.Time())
            tr = t.transform.translation
            class P:  # noqa: N801 - tiny adapter
                x = tr.x
                y = tr.y
            map_err = self._dist(P, gt_p)
            map_yaw = _yaw(t.transform.rotation.z, t.transform.rotation.w)
            yaw_err = _wrap_deg(map_yaw - gt_yaw)
        except Exception:
            pass

        print(f"{v_wheel:8.2f} {v_gt:8.2f} {slip:8.2f} "
              f"{odom_err:9.2f} {map_err:8.2f} {yaw_err:8.1f}", flush=True)


def main():
    rclpy.init()
    rclpy.spin(NavDiag())


if __name__ == "__main__":
    main()
