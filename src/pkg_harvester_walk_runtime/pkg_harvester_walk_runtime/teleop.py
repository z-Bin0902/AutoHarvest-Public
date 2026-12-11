"""Keyboard teleoperation of the tracks through the C8 ros2_control controller (special situations).

Keys (terminal; hold to drive, releasing every key stops within the deadman time):
  w / s    drive forward / reverse            a / d   turn left / right (bounded curvature, no pivot)
  space    stop now                           e       request C8 automatic (only at standstill)
  + / -    speed limit up / down              q       stop, disable C8, release, quit
Ownership: publishes /walk/manual_override = true; walk_runtime then halts, disables C8 and releases
/c8_track_controller/commands. Teleop drives only while it is the single publisher on that topic, stops
on /mission/estop or /mission/pause, and never re-enables the autonomous mission when it exits.
"""
import json
import math
import os
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path


class TeleopLogic:
    """Key events -> rate-limited (v, w) and left/right track speeds; pure, testable."""
    def __init__(self, gauge, min_radius, v_forward=.5, v_reverse=.3, accel=.35, decel=.6, turn_radius=6.,
                 deadman_s=.7, steer_hold_s=.6):
        self.gauge, self.min_radius = float(gauge), float(min_radius)
        self.limit_forward, self.limit_reverse = float(v_forward), float(v_reverse)
        self.fixed_field_request = False
        self.max_forward, self.max_reverse = 1., .6
        self.accel, self.decel = float(accel), float(decel)
        self.turn_radius = max(float(turn_radius), self.min_radius)
        self.deadman_s, self.steer_hold_s = float(deadman_s), float(steer_hold_s)
        self.drive = 0            # +1 forward, -1 reverse, 0 none
        self.steer = 0            # +1 left, -1 right
        self.last_drive = self.last_steer = -1e9
        self.v = 0.
        self.stop_now = False

    def key(self, k, now):
        if k in ('w', 's'):
            self.drive, self.last_drive, self.stop_now = (1 if k == 'w' else -1), now, False
        elif k in ('a', 'd'):
            self.steer, self.last_steer = (1 if k == 'a' else -1), now
            if self.drive:
                self.last_drive = now     # turning while moving keeps the current drive direction alive
        elif k == ' ':
            self.drive, self.steer, self.stop_now = 0, 0, True
        elif k == '+' and not self.fixed_field_request:
            self.limit_forward = min(self.max_forward, self.limit_forward + .1)
            self.limit_reverse = min(self.max_reverse, self.limit_reverse + .05)
        elif k == '-' and not self.fixed_field_request:
            self.limit_forward = max(.1, self.limit_forward - .1)
            self.limit_reverse = max(.1, self.limit_reverse - .05)

    def step(self, now, dt, allowed=True):
        if now - self.last_drive > self.deadman_s:
            self.drive = 0
        if now - self.last_steer > self.steer_hold_s:
            self.steer = 0
        target = 0.
        if allowed and self.drive > 0:
            target = self.limit_forward
        elif allowed and self.drive < 0:
            target = -self.limit_reverse
        if self.stop_now or not allowed:
            target = 0.
        if self.v and target and math.copysign(1, target) != math.copysign(1, self.v):
            target = 0.           # direction change: stop first
        rate = self.accel if abs(target) > abs(self.v) else self.decel
        if self.stop_now or not allowed:
            rate = max(rate, 1.0)
        if self.fixed_field_request:
            self.v = target  # No nonzero deceleration tail after a stop or deadman expiry.
        else:
            dv = max(-rate * dt, min(rate * dt, target - self.v))
            self.v += dv
        if abs(self.v) < 1e-3 and target == 0.:
            self.v = 0.
            self.stop_now = False
        kappa = self.steer / self.turn_radius
        w = self.v * kappa             # |w| <= |v| / Rmin: never a pivot turn
        left, right = self.v - w * self.gauge / 2, self.v + w * self.gauge / 2
        return self.v, w, left, right


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool
    from std_srvs.srv import SetBool
    from ament_index_python.packages import get_package_share_directory

    rclpy.init()
    node = Node('walk_teleop')
    vehicle = json.loads((Path(get_package_share_directory('pkg_harvester_description'))/'config/tracked_measured.json').read_text())
    pl = vehicle['planning']
    p = {k: node.declare_parameter(k, v).value for k, v in dict(v_forward=.5, v_reverse=.3, accel=.35, decel=.6,
                                                                turn_radius=6., deadman_s=.7, rate_hz=20.).items()}
    logic = TeleopLogic(pl['geometric_track_gauge_m'], min(pl['minimum_left_radius_m'], pl['minimum_right_radius_m']),
                        p['v_forward'], p['v_reverse'], p['accel'], p['decel'], p['turn_radius'], p['deadman_s'])
    field_keyboard = node.declare_parameter('field_keyboard',False).value
    topic = '/c8_keyboard_controller/commands' if field_keyboard else '/c8_track_controller/commands'
    if field_keyboard:
        logic.max_forward, logic.max_reverse = .20, .15
        logic.fixed_field_request = node.declare_parameter('fixed_field_request',False).value
        print('实车键盘：现场按 e 使能。按住 w 前进、s 倒车；a / d 转向，空格停车，q 退出。',flush=True)
        if logic.fixed_field_request:
            fixed_request = node.declare_parameter('fixed_request_value', 200).value  # Older launchers used 200.
            print(f'行走请求固定 {fixed_request}/1000。+ 和 - 不调速。松键超时或按空格后请求归零。', flush=True)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    override = node.create_publisher(Bool, '/walk/manual_override', latched)
    enable = node.create_client(SetBool, '/c8/keyboard_enable' if field_keyboard else '/c8/enable')
    state = dict(estop=False, pause=False, quit=False, note='')
    node.create_subscription(Bool, '/mission/estop', lambda m: state.update(estop=m.data), 1)
    node.create_subscription(Bool, '/mission/pause', lambda m: state.update(pause=m.data), 1)
    override.publish(Bool(data=True))
    deadline = time.monotonic() + 5.
    while time.monotonic() < deadline and node.count_publishers(topic) > 0:
        rclpy.spin_once(node, timeout_sec=.1)
    if node.count_publishers(topic) > 0:
        print('Another node still publishes %s; teleop refuses to drive.' % topic, file=sys.stderr)
        override.publish(Bool(data=False))
        node.destroy_node()
        rclpy.try_shutdown()
        return 2
    pub = node.create_publisher(JointState, topic, 1)

    def call_enable(on):
        if not enable.service_is_ready():
            state['note'] = 'C8 enable service unavailable'
            return
        req = SetBool.Request()
        req.data = on
        future = enable.call_async(req)
        future.add_done_callback(lambda f: state.update(note='C8 %s: %s' % ('enable' if on else 'disable',
                                                                            getattr(f.result(), 'message', 'failed'))))

    keys = []
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd) if os.isatty(fd) else None

    def reader():
        while not state['quit']:
            if select.select([sys.stdin], [], [], .1)[0]:
                c = sys.stdin.read(1)
                if c:
                    keys.append(c.lower())

    last = [time.monotonic()]

    def tick():
        now = time.monotonic()
        dt, last[0] = min(.2, now - last[0]), now
        while keys:
            k = keys.pop(0)
            if k == 'q':
                state['quit'] = True
            elif k == 'e':
                if logic.v == 0.:
                    call_enable(True)
                else:
                    state['note'] = 'stop before enabling C8'
            else:
                logic.key(k, now)
        single = node.count_publishers(topic) == 1
        allowed = single and not state['estop'] and not state['pause'] and not state['quit']
        v, w, left, right = logic.step(now, dt, allowed)
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = ['left_track_joint', 'right_track_joint']
        msg.velocity = [left, right]
        pub.publish(msg)
        why = 'ESTOP' if state['estop'] else 'PAUSE' if state['pause'] else '' if single else 'SECOND PUBLISHER'
        if logic.fixed_field_request:
            sys.stdout.write('\r键盘行走请求 前进 %3d  倒车 %3d  %s %s\x1b[K' % (
                fixed_request if v > 0 else 0, fixed_request if v < 0 else 0, why, state['note']))
        else:
            sys.stdout.write('\rv %+5.2f m/s  w %+5.2f rad/s  L %+5.2f R %+5.2f  limit %.1f/%.1f  %s %s\x1b[K' % (
                v, w, left, right, logic.limit_forward, logic.limit_reverse, why, state['note']))
        sys.stdout.flush()

    if not logic.fixed_field_request:
        print(__doc__)
    timer = None
    try:
        if saved is not None:
            tty.setcbreak(fd)
        threading.Thread(target=reader, daemon=True).start()
        timer = node.create_timer(1. / p['rate_hz'], tick)
        while rclpy.ok() and not state['quit']:
            rclpy.spin_once(node, timeout_sec=.05)
        # bring the tracks to zero before releasing
        end = time.monotonic() + 3.
        while time.monotonic() < end and logic.v != 0.:
            rclpy.spin_once(node, timeout_sec=.05)
    except KeyboardInterrupt:
        pass
    finally:
        state['quit'] = True
        if saved is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        try:
            if timer is not None:
                node.destroy_timer(timer)   # tick() must not publish on the track topic once it is released
            for _ in range(3):
                msg = JointState()
                msg.name = ['left_track_joint', 'right_track_joint']
                msg.velocity = [0., 0.]
                pub.publish(msg)
            call_enable(False)
            t_end = time.monotonic() + 1.
            while time.monotonic() < t_end:
                rclpy.spin_once(node, timeout_sec=.05)
            node.destroy_publisher(pub)
            override.publish(Bool(data=False))
            rclpy.spin_once(node, timeout_sec=.2)
        finally:
            print('\nteleop released the tracks; walk_runtime stays halted until an operator /walk/start')
            node.destroy_node()
            rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
