#!/usr/bin/env python3
"""Scripted open-loop drive pattern for LIO smoke tests (no Nav2 needed).

Publishes Twist on the ackermann controller reference topic:
    straight -> arc (180 deg left) -> straight -> arc ... ("stadium" laps).
Defaults: v=1.5 m/s, wz=0.2 rad/s -> R=7.5 m (vehicle min radius 5.5 m).
The controller's reference_timeout (0.5 s) stops the robot if this node dies.
Runs on sim time; waits for /clock before starting.
"""

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class DrivePattern(Node):

    def __init__(self):
        super().__init__('drive_pattern')
        self.declare_parameter('cmd_topic',
                               '/ackermann_steering_controller/reference_unstamped')
        self.declare_parameter('v', 1.5)
        self.declare_parameter('wz', 0.2)
        self.declare_parameter('straight_time', 15.0)
        self.declare_parameter('arc_deg', 180.0)
        self.declare_parameter('laps', 1)
        self.declare_parameter('start_delay', 5.0)
        self.declare_parameter('ramp_time', 5.0)
        self.declare_parameter('rate', 20.0)

        self.v_target = float(self.get_parameter('v').value)
        wz = float(self.get_parameter('wz').value)
        if abs(wz) < 1e-6:
            wz = 0.2
        st = float(self.get_parameter('straight_time').value)
        arc_deg = float(self.get_parameter('arc_deg').value)
        arc_t = math.radians(arc_deg) / abs(wz)
        laps = int(self.get_parameter('laps').value)
        self.start_delay = float(self.get_parameter('start_delay').value)
        self.ramp_time = float(self.get_parameter('ramp_time').value)

        self.segments = []
        for _ in range(laps * 2):
            self.segments.append(('straight', st, self.v_target, 0.0))
            self.segments.append(('arc', arc_t, self.v_target, wz))
        self.segments.append(('stop', 1.0, 0.0, 0.0))

        self.t0 = None
        self.seg_idx = -1
        self.done = False
        self.pub = self.create_publisher(Twist,
                                         str(self.get_parameter('cmd_topic').value), 10)
        self.timer = self.create_timer(1.0 / float(self.get_parameter('rate').value),
                                       self._tick)
        total = sum(s[1] for s in self.segments) + self.start_delay + self.ramp_time
        self.get_logger().info(
            f'{laps} lap(s): straight {st:.0f}s + arc {arc_deg:.0f}deg/{arc_t:.0f}s '
            f'@ v={self.v_target:.1f} wz={wz:.2f} (R={self.v_target / abs(wz):.1f} m); '
            f'ramp {self.ramp_time:.0f}s; ~{total:.0f}s sim time')

    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0:
            return                       # sim clock not up yet
        if self.t0 is None:
            self.t0 = now
        el = now - self.t0
        msg = Twist()
        if el < self.start_delay:
            self.pub.publish(msg)
            return
        el -= self.start_delay

        # Speed ramp: linearly accelerate from 0 to v_target over ramp_time.
        # This gives Point-LIO's EKF time to converge the velocity estimate
        # instead of oscillating when the robot suddenly jumps to full speed.
        if self.ramp_time > 0 and el < self.ramp_time:
            ramp_v = self.v_target * (el / self.ramp_time)
            msg.linear.x = ramp_v
            self.pub.publish(msg)
            return
        el -= self.ramp_time

        for i, (name, dur, v, wz) in enumerate(self.segments):
            if el < dur:
                if i != self.seg_idx:
                    self.seg_idx = i
                    self.get_logger().info(
                        f'segment {i + 1}/{len(self.segments)}: {name} ({dur:.0f}s)')
                msg.linear.x = v
                msg.angular.z = wz
                self.pub.publish(msg)
                return
            el -= dur
        if not self.done:
            self.done = True
            self.get_logger().info('pattern done - holding zero cmd (Ctrl-C to exit)')
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DrivePattern()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
