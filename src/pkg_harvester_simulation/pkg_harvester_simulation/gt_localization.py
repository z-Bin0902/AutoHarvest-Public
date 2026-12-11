#!/usr/bin/env python3
"""Ground-truth "perfect SLAM" for the coverage demo.

Publishes map->odom so that map->base_footprint EXACTLY equals the Gazebo
ground-truth pose (/ground_truth/odom). Use this INSTEAD of slam.launch.py to
validate the coverage mission with drift-free localization. Open-field LiDAR
SLAM drift is a separate workstream (GPS+SLAM fusion to follow).

    map->odom = (map->base)_groundtruth  *  (odom->base)^-1      [SE(2), flat field]

ekf_filter_node_odom still owns odom->base (smooth), exactly as it did under
SLAM; this node only swaps the slam_toolbox map->odom corrector for a perfect
one. The robot spawns at world (0,0) = map origin, so the ground-truth world
pose IS map->base.

Run:  ros2 launch pkg_harvester_simulation gt_localization.launch.py
      (in place of slam.launch.py)
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration

import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry


def _yaw(z, w):
    # planar yaw from a (z, w) quaternion (x, y ~ 0 on a flat field)
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


class GtLocalization(Node):
    def __init__(self):
        super().__init__("gt_localization")
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.robot_frame = self.declare_parameter("robot_frame", "base_footprint").value
        self.gt_topic = self.declare_parameter("gt_topic", "/ground_truth/odom").value
        # stamp map->odom slightly ahead so the controller never extrapolates
        self.future = float(self.declare_parameter("future_dating", 0.2).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)
        self.create_subscription(Odometry, self.gt_topic, self._on_gt, 10)
        self.get_logger().info(
            "gt_localization: map->odom from %s (perfect SLAM substitute)" % self.gt_topic)

    def _on_gt(self, msg):
        # map->base from ground truth (planar)
        mb_x = msg.pose.pose.position.x
        mb_y = msg.pose.pose.position.y
        mb_th = _yaw(msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)

        # odom->base from ekf_odom (latest available)
        try:
            t = self.tf_buffer.lookup_transform(self.odom_frame, self.robot_frame, Time())
        except Exception:
            return
        ob_x = t.transform.translation.x
        ob_y = t.transform.translation.y
        ob_th = _yaw(t.transform.rotation.z, t.transform.rotation.w)

        # base->odom = (odom->base)^-1
        c, s = math.cos(ob_th), math.sin(ob_th)
        bo_x = -(c * ob_x + s * ob_y)
        bo_y = -(-s * ob_x + c * ob_y)
        bo_th = -ob_th

        # map->odom = map->base * base->odom
        cm, sm = math.cos(mb_th), math.sin(mb_th)
        mo_x = mb_x + (cm * bo_x - sm * bo_y)
        mo_y = mb_y + (sm * bo_x + cm * bo_y)
        mo_th = mb_th + bo_th

        out = TransformStamped()
        out.header.stamp = (self.get_clock().now() + Duration(seconds=self.future)).to_msg()
        out.header.frame_id = self.map_frame
        out.child_frame_id = self.odom_frame
        out.transform.translation.x = mo_x
        out.transform.translation.y = mo_y
        out.transform.translation.z = 0.0
        out.transform.rotation.z = math.sin(mo_th * 0.5)
        out.transform.rotation.w = math.cos(mo_th * 0.5)
        self.br.sendTransform(out)


def main(args=None):
    rclpy.init(args=args)
    node = GtLocalization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()