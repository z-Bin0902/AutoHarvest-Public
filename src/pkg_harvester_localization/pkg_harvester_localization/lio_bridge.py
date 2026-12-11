#!/usr/bin/env python3
"""Bridge Point-LIO odometry into the mission TF tree (map->odom).

Point-LIO publishes lio_odom -> lio_body (= IMU pose) on /aft_mapped_to_init,
in an ISOLATED TF sub-tree that never touches the mission tree.  This node
computes map -> odom so that map -> base_footprint matches the LIO-estimated
base pose, making it a drop-in replacement for gt_localization.py.

ANCHORING (conjugate form):
  coverage.yaml convention: map origin = robot spawn point (base, not IMU).
  Point-LIO anchors lio_odom at the IMU startup pose.  Re-anchor to base:

      map->base(t) = T_base_imu . T_lio(t) . T_imu_base     [conjugate]

  where T_base_imu = base_footprint -> imu_link (static, from URDF via TF,
  ~1.43 m forward, zero yaw on this vehicle).  Left-multiplication shifts
  the origin from IMU-spawn to base-spawn; right-multipulation rotates the
  body point from IMU to base.  Omitting either side leaves a 1.43 m
  start-offset that rotates with heading.

SE(2) PROJECTION:
  z / roll / pitch are dropped (flat-field assumption).  LIO output carries
  full 3D; the mission tree is 2D.  Without projection, a small pitch in
  the LIO estimate injects a spurious z into map->odom that can cause
  costmap / footprint projection issues.

FUTURE-DATING:
  map->odom is stamped 0.2 s ahead (same as gt_localization) so MPPI's
  20 Hz controller never hits a TF extrapolation abort on the 10 Hz LIO
  updates.  Additionally, a 20 Hz timer re-publishes the latest map->odom
  to keep the TF buffer fresh between LIO messages.

INIT SETTLE:
  The first `init_settle_s` seconds of LIO output are skipped (filter
  convergence transient).  During this time an identity map->odom is
  published so the mission tree has a valid transform.
"""

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time

import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry


def _quat_to_yaw(x, y, z, w):
    """Quaternion -> planar yaw (rad)."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return 0.0
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _se2_inv(x, y, th):
    """Inverse of SE(2) transform (x, y, th) -> (x', y', th')."""
    c, s = math.cos(th), math.sin(th)
    return (-c * x - s * y, s * x - c * y, -th)


def _se2_mul(a, b):
    """SE(2) composition: a * b."""
    ca, sa = math.cos(a[2]), math.sin(a[2])
    return (a[0] + ca * b[0] - sa * b[1],
            a[1] + sa * b[0] + ca * b[1],
            a[2] + b[2])


class LioBridge(Node):

    def __init__(self):
        super().__init__('lio_bridge')
        p = self.declare_parameter
        p('lio_topic', '/aft_mapped_to_init')
        p('map_frame', 'map')
        p('odom_frame', 'odom')
        p('robot_frame', 'base_footprint')
        p('imu_frame', 'imu_link')
        p('future_dating', 0.2)
        p('init_settle_s', 5.0)
        p('publish_rate', 20.0)

        g = lambda k: self.get_parameter(k).value
        self.lio_topic = str(g('lio_topic'))
        self.map_frame = str(g('map_frame'))
        self.odom_frame = str(g('odom_frame'))
        self.robot_frame = str(g('robot_frame'))
        self.imu_frame = str(g('imu_frame'))
        self.future = float(g('future_dating'))
        self.init_settle = float(g('init_settle_s'))

        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.br = tf2_ros.TransformBroadcaster(self)
        self.static_br = tf2_ros.StaticTransformBroadcaster(self)

        # SE(2) extrinsics (static, from URDF via TF)
        self.T_base_imu = None    # base_footprint -> imu_link
        self.T_imu_base = None    # inverse

        # Latest map->odom (SE(2))
        self.mo_x, self.mo_y, self.mo_th = 0.0, 0.0, 0.0
        self.have_map_odom = False

        # Init settle tracking
        self.first_lio_t = None

        self.create_subscription(Odometry, self.lio_topic, self._on_lio, 50)
        self._tf_timer = self.create_timer(1.0, self._try_extrinsic)
        self._pub_timer = self.create_timer(
            1.0 / float(g('publish_rate')), self._publish_tf)

        self.get_logger().info(
            f'lio_bridge: {self.lio_topic} -> {self.map_frame}->{self.odom_frame} '
            f'(init_settle={self.init_settle}s, future={self.future}s, '
            f'republish={float(g("publish_rate")):.0f} Hz)')

    def _try_extrinsic(self):
        """Look up the static base_footprint -> imu_link transform (SE(2))."""
        if self.T_base_imu is not None:
            return
        try:
            t = self.tf_buf.lookup_transform(
                self.robot_frame, self.imu_frame, Time())
        except Exception as e:
            if not hasattr(self, '_ext_warned'):
                self.get_logger().warn(
                    f'waiting for TF {self.robot_frame}->{self.imu_frame}: {e}')
                self._ext_warned = True
            return
        x = t.transform.translation.x
        y = t.transform.translation.y
        q = t.transform.rotation
        th = _quat_to_yaw(q.x, q.y, q.z, q.w)
        self.T_base_imu = (x, y, th)
        self.T_imu_base = _se2_inv(x, y, th)
        self.get_logger().info(
            f'base->{self.imu_frame} SE(2): ({x:.3f}, {y:.3f}, '
            f'{math.degrees(th):.1f} deg) -- conjugate anchor locked')

        # Publish static lio_odom -> map TF so RViz can display LIO point
        # clouds (/cloud_registered) and paths (/path) in the map frame.
        # Derivation: map->lio_odom = T_base_imu (static, follows from the
        # conjugate form map->base = T_base_imu . lio_tf . T_imu_base for
        # any lio_tf).  Hence lio_odom->map = T_imu_base (inverse).
        smsg = TransformStamped()
        smsg.header.stamp = self.get_clock().now().to_msg()
        smsg.header.frame_id = 'lio_odom'
        smsg.child_frame_id = self.map_frame
        smsg.transform.translation.x = self.T_imu_base[0]
        smsg.transform.translation.y = self.T_imu_base[1]
        smsg.transform.rotation.z = math.sin(self.T_imu_base[2] * 0.5)
        smsg.transform.rotation.w = math.cos(self.T_imu_base[2] * 0.5)
        self.static_br.sendTransform(smsg)
        self.get_logger().info(
            f'static TF lio_odom->{self.map_frame} published '
            f'({self.T_imu_base[0]:.3f}, {self.T_imu_base[1]:.3f}, '
            f'{math.degrees(self.T_imu_base[2]):.1f} deg)')

        self._tf_timer.cancel()

    def _on_lio(self, msg: Odometry):
        """LIO odometry callback: compute map->odom."""
        if self.T_base_imu is None:
            if not hasattr(self, '_lio_no_ext'):
                self.get_logger().warn(
                    'LIO msg received but extrinsic not yet locked — dropping')
                self._lio_no_ext = True
            return

        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.first_lio_t is None:
            self.first_lio_t = t
            self.get_logger().info(
                f'first LIO msg at t={t:.1f}s; settling {self.init_settle}s')
        if t - self.first_lio_t < self.init_settle:
            return  # skip init transient

        # T_lio(t): lio_odom -> lio_body (= IMU pose), projected to SE(2)
        pp = msg.pose.pose.position
        qq = msg.pose.pose.orientation
        lio = (pp.x, pp.y,
               _quat_to_yaw(qq.x, qq.y, qq.z, qq.w))

        # Conjugate: map->base = T_base_imu . T_lio . T_imu_base
        mb = _se2_mul(_se2_mul(self.T_base_imu, lio), self.T_imu_base)

        # odom->base from EKF (latest available)
        try:
            ot = self.tf_buf.lookup_transform(
                self.odom_frame, self.robot_frame, Time())
        except Exception as e:
            if not hasattr(self, '_odom_warned'):
                self.get_logger().warn(
                    f'cannot lookup {self.odom_frame}->{self.robot_frame}: {e}')
                self._odom_warned = True
            return
        ob_x = ot.transform.translation.x
        ob_y = ot.transform.translation.y
        oq = ot.transform.rotation
        ob_th = _quat_to_yaw(oq.x, oq.y, oq.z, oq.w)

        # map->odom = map->base . (odom->base)^{-1}
        bo = _se2_inv(ob_x, ob_y, ob_th)
        mo = _se2_mul(mb, bo)

        self.mo_x, self.mo_y, self.mo_th = mo
        self.have_map_odom = True

    def _publish_tf(self):
        """Re-publish the latest map->odom at high rate with future-dating.

        If no LIO data has been processed yet (init settle or waiting for
        extrinsics), publish an identity map->odom so the mission tree has
        a valid transform — matching the docstring contract."""
        out = TransformStamped()
        out.header.stamp = (self.get_clock().now()
                            + Duration(seconds=self.future)).to_msg()
        out.header.frame_id = self.map_frame
        out.child_frame_id = self.odom_frame
        if self.have_map_odom:
            out.transform.translation.x = self.mo_x
            out.transform.translation.y = self.mo_y
            out.transform.rotation.z = math.sin(self.mo_th * 0.5)
            out.transform.rotation.w = math.cos(self.mo_th * 0.5)
        else:
            # identity transform — keeps the TF tree connected during startup
            out.transform.rotation.w = 1.0
        self.br.sendTransform(out)


def main(args=None):
    rclpy.init(args=args)
    node = LioBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
