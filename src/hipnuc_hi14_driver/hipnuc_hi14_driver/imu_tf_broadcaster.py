# -*- coding: utf-8 -*-
"""把 /imu/data 的姿态转成 TF（world→imu_link），供 RViz 观察。

驱动发布的 orientation 是 IMU 内部融合姿态；本节点只做可视化用途，
不参与任何定位链路（Point-LIO 只吃原始 acc/gyr）。
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class ImuTfBroadcaster(Node):

    def __init__(self):
        super().__init__("imu_tf_broadcaster")
        p = self.declare_parameter
        self.imu_topic = p("imu_topic", "/imu/data").value
        self.parent_frame = p("parent_frame", "world").value
        self.child_frame = p("child_frame", "").value   # 空 = 用消息 frame_id
        self.max_rate = float(p("max_rate_hz", 50.0).value)
        self._min_period_ns = int(1e9 / self.max_rate) if self.max_rate > 0 else 0
        self._last_ns = 0
        self._warned_no_ori = False
        self._tf = TransformBroadcaster(self)
        self.create_subscription(Imu, self.imu_topic, self._on_imu,
                                 qos_profile_sensor_data)
        self.get_logger().info(
            "IMU→TF: %s → %s/%s @≤%.0fHz"
            % (self.imu_topic, self.parent_frame,
               self.child_frame or "<msg frame_id>", self.max_rate))

    def _on_imu(self, msg: Imu):
        if msg.orientation_covariance[0] < 0.0:
            if not self._warned_no_ori:
                self._warned_no_ori = True
                self.get_logger().warn(
                    "消息无有效姿态（orientation_covariance[0]=-1），不发 TF")
            return
        now_ns = self.get_clock().now().nanoseconds
        if self._min_period_ns and now_ns - self._last_ns < self._min_period_ns:
            return
        self._last_ns = now_ns
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = self.parent_frame
        t.child_frame_id = self.child_frame or msg.header.frame_id
        t.transform.rotation = msg.orientation
        self._tf.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = ImuTfBroadcaster()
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
