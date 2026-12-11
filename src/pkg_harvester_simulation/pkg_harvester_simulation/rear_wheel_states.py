#!/usr/bin/env python3
"""Publish stable joint states for the free-rolling rear wheels.

The rear wheel SPIN joints (wheel_rl/rr) are intentionally left OUT of
ros2_control so Gazebo physics rolls them freely (see ros2_control.xacro).
That means joint_state_broadcaster does NOT publish them, so robot_state_publisher
cannot seat the rear-wheel links and RViz shows them detached.

This tiny node publishes those two joints (at 0) on /joint_states at a steady
rate. robot_state_publisher merges them with the broadcaster's joints (each joint
has exactly one publisher, so no flicker), seating the rear wheels correctly.
They will not visually spin (cosmetic only); their physics is unaffected.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class RearWheelStates(Node):
    def __init__(self):
        super().__init__("rear_wheel_states")
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.timer = self.create_timer(0.1, self.tick)   # 10 Hz

    def tick(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ["wheel_rl_joint", "wheel_rr_joint"]
        msg.position = [0.0, 0.0]
        self.pub.publish(msg)


def main():
    rclpy.init()
    rclpy.spin(RearWheelStates())


if __name__ == "__main__":
    main()