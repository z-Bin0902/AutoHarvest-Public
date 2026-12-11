#!/usr/bin/env python3
"""Sensor sanity check: subscribe to every sensor topic, publish a
DiagnosticArray on /diagnostics summarising each sensor's rate, age, and
content sanity. Visualize with rqt_robot_monitor (auto-launched by
sensor_check.launch.py).

Two checking layers:
  1. rate / age - is the topic alive and at the expected frequency.
  2. content    - is the payload plausible (gravity vector ~9.81 for IMU,
                  non-zero K matrix for CameraInfo, at least one finite
                  range for LiDAR, etc.). Content only runs once rate/age
                  is OK -- a dead topic can't have plausible content.

CLI:
  --duration N   exit after N (sim) seconds with a PASS/FAIL summary and
                 status code (0 = all OK or WARN, 1 = any ERROR or stale
                 topic). N=0 (default) runs forever (interactive use).
"""
import argparse
import math
import sys
import time
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import (
    CameraInfo, Image, Imu, JointState, LaserScan, NavSatFix, PointCloud2,
)
from tf2_msgs.msg import TFMessage
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

try:
    import numpy as np
    _HAVE_NUMPY = True
except ImportError:
    _HAVE_NUMPY = False


# Frames every check is expected to find on either /tf or /tf_static.
# Any frame missing after a few seconds is an ERROR -- it means RSP
# never published it (URDF wrong) or the bridge dropped it.
REQUIRED_FRAMES = {
    "base_link", "chassis_frame",
    "lidar_link", "imu_link",
    "camera_link", "camera_optical_link",
    "gps_link",
}


# ---------------------------------------------------------------------------
# Stat: per-topic running rate + last message
# ---------------------------------------------------------------------------
class Stat:
    """Window length is auto-sized to ~5s of expected traffic:
       50 samples for 10 Hz LiDAR, 5 samples for 1 Hz GPS, 500 for IMU.
       Avoids noisy rate estimates on fast topics and slow reaction on
       sparse ones."""
    def __init__(self, label, expected_hz, content_check=None):
        self.label = label
        self.expected_hz = expected_hz
        self.content_check = content_check
        self.count = 0
        self.last_msg = None
        self.last_t = None
        window = max(10, int(expected_hz * 5)) if expected_hz > 0 else 50
        self.ts = deque(maxlen=window)

    def on_msg(self, msg):
        self.count += 1
        self.last_msg = msg
        now = time.time()
        self.last_t = now
        self.ts.append(now)

    def rate(self):
        if len(self.ts) < 2:
            return 0.0
        dt = self.ts[-1] - self.ts[0]
        return (len(self.ts) - 1) / dt if dt > 0 else 0.0

    def age(self):
        return time.time() - self.last_t if self.last_t else float("inf")


# ---------------------------------------------------------------------------
# Content checkers: each returns (level, short_message) or None if data
# looks fine. They only run when rate/age is OK -- they layer "is the
# data correct" on top of "does the data exist".
# ---------------------------------------------------------------------------
def check_scan(m):
    n = len(m.ranges)
    if n == 0:
        return DiagnosticStatus.ERROR, "empty ranges array"
    valid = sum(1 for r in m.ranges
                if math.isfinite(r) and m.range_min < r < m.range_max)
    # Open field returns mostly inf; require >=1 hit just to confirm the
    # sensor is rendering against *something*. Tune up once a real world
    # with crops/obstacles is loaded.
    if valid == 0:
        return DiagnosticStatus.WARN, "all rays inf/out-of-range (open scene?)"
    return None


def check_imu(m):
    a = m.linear_acceleration
    norm = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
    # gz IMU includes gravity by default; a static robot should read ~9.81.
    # Loose envelope (8 to 11) tolerates a moving harvester.
    if not (8.0 <= norm <= 11.0):
        return DiagnosticStatus.WARN, f"|a|={norm:.2f} m/s^2 (expect ~9.81)"
    return None


def check_gps(m):
    # NavSatStatus.STATUS_NO_FIX = -1
    if m.status.status < 0:
        return DiagnosticStatus.ERROR, "no fix (status=-1)"
    if not (math.isfinite(m.latitude) and math.isfinite(m.longitude)):
        return DiagnosticStatus.ERROR, "non-finite lat/lon"
    return None


def check_image_rgb(m):
    if m.width == 0 or m.height == 0:
        return DiagnosticStatus.ERROR, "0x0 image"
    if not _HAVE_NUMPY:
        return None
    arr = np.frombuffer(m.data, dtype=np.uint8)
    if arr.size == 0:
        return DiagnosticStatus.ERROR, "empty image buffer"
    sub = arr[::max(1, arr.size // 4096)]
    mean = float(sub.mean())
    if mean < 2.0:
        return DiagnosticStatus.WARN, f"image nearly black (mean={mean:.1f})"
    if mean > 253.0:
        return DiagnosticStatus.WARN, f"image saturated (mean={mean:.1f})"
    return None


def check_image_depth(m):
    if m.width == 0 or m.height == 0:
        return DiagnosticStatus.ERROR, "0x0 depth"
    if not _HAVE_NUMPY:
        return None
    if m.encoding == "32FC1":
        arr = np.frombuffer(m.data, dtype=np.float32)
    elif m.encoding == "16UC1":
        arr = np.frombuffer(m.data, dtype=np.uint16).astype(np.float32) / 1000.0
    else:
        return DiagnosticStatus.WARN, f"unknown depth encoding [{m.encoding}]"
    finite = np.isfinite(arr) & (arr > 0)
    if not bool(finite.any()):
        return DiagnosticStatus.ERROR, "all depth pixels NaN/0"
    return None


def check_camera_info(m):
    if m.width == 0 or m.height == 0:
        return DiagnosticStatus.ERROR, "0x0 calibration"
    if len(m.k) < 9 or m.k[0] == 0.0:
        return DiagnosticStatus.ERROR, "K[0] (fx) is zero -- uncalibrated"
    return None


def check_pointcloud(m):
    pts = m.width * m.height
    if pts == 0:
        return DiagnosticStatus.WARN, "0 points"
    return None


def check_joint(m):
    if len(m.name) == 0:
        return DiagnosticStatus.ERROR, "0 joints in message"
    return None


# ---------------------------------------------------------------------------
# TF is special: rate doesn't matter (latched static + sporadic dynamic).
# We track which frames were ever seen and flag missing required ones.
# ---------------------------------------------------------------------------
class TFTracker:
    def __init__(self):
        self.seen = set()
        self.count_dynamic = 0
        self.count_static = 0
        self.last_t = None

    def on_dynamic(self, msg):
        self.count_dynamic += 1
        self.last_t = time.time()
        for tf in msg.transforms:
            self.seen.add(tf.header.frame_id)
            self.seen.add(tf.child_frame_id)

    def on_static(self, msg):
        self.count_static += 1
        self.last_t = time.time()
        for tf in msg.transforms:
            self.seen.add(tf.header.frame_id)
            self.seen.add(tf.child_frame_id)


class SensorCheck(Node):
    def __init__(self, duration=0.0):
        super().__init__("sensor_check")
        self.duration = duration
        self.start_t = time.time()

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        # /tf_static is latched -- publisher uses TRANSIENT_LOCAL. Without
        # matching durability we never get the one-shot message and every
        # fixed-joint frame looks "missing".
        rel_latch = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.stats = {
            "scan":     Stat("LiDAR  /scan",                10, check_scan),
            "scan_pc":  Stat("LiDAR  /scan/points",         10, check_pointcloud),
            "imu":      Stat("IMU    /imu/data",           100, check_imu),
            "gps":      Stat("GPS    /gps/fix",              1, check_gps),
            "rgb":      Stat("Camera /camera/image",        30, check_image_rgb),
            "depth":    Stat("Camera /camera/depth_image",  30, check_image_depth),
            "info":     Stat("Camera /camera/camera_info",  30, check_camera_info),
            "cam_pc":   Stat("Camera /camera/points",       30, check_pointcloud),
            "joint":    Stat("Joints /joint_states",        50, check_joint),
        }

        self.tf = TFTracker()

        self.create_subscription(LaserScan, "/scan",
            lambda m: self.stats["scan"].on_msg(m), be)
        self.create_subscription(PointCloud2, "/scan/points",
            lambda m: self.stats["scan_pc"].on_msg(m), be)
        self.create_subscription(Imu, "/imu/data",
            lambda m: self.stats["imu"].on_msg(m), be)
        self.create_subscription(NavSatFix, "/gps/fix",
            lambda m: self.stats["gps"].on_msg(m), be)
        self.create_subscription(Image, "/camera/image",
            lambda m: self.stats["rgb"].on_msg(m), be)
        self.create_subscription(Image, "/camera/depth_image",
            lambda m: self.stats["depth"].on_msg(m), be)
        self.create_subscription(CameraInfo, "/camera/camera_info",
            lambda m: self.stats["info"].on_msg(m), be)
        self.create_subscription(PointCloud2, "/camera/points",
            lambda m: self.stats["cam_pc"].on_msg(m), be)
        self.create_subscription(JointState, "/joint_states",
            lambda m: self.stats["joint"].on_msg(m), rel)
        self.create_subscription(TFMessage, "/tf",
            lambda m: self.tf.on_dynamic(m), rel)
        self.create_subscription(TFMessage, "/tf_static",
            lambda m: self.tf.on_static(m), rel_latch)

        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self.publish_diag)
        if self.duration > 0:
            # ROS timer respects use_sim_time, so if the sim pauses the
            # duration countdown pauses too. Intentional: we want N seconds
            # of *simulation*, not wall clock.
            self.create_timer(self.duration, self._on_duration_elapsed)

        if not _HAVE_NUMPY:
            self.get_logger().warn(
                "numpy not available -- image/depth content checks are reduced"
            )
        self.get_logger().info(
            "sensor_check up, /diagnostics @ 1 Hz"
            + (f", will summarize and exit after {self.duration:.0f}s sim time"
               if self.duration > 0 else "")
        )

    # -------- per-tick publish --------
    def publish_diag(self):
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()

        # Camera-derived topics gracefully say "disabled" when the camera
        # is off (so they don't show permanent ERROR).
        for key in ("rgb", "depth", "info", "cam_pc"):
            s = self.stats[key]
            if s.count == 0 and (time.time() - self.start_t) > 5.0:
                s.expected_hz = 0

        for key, s in self.stats.items():
            level, message = self._classify(s)
            status = DiagnosticStatus(
                name=f"sim_sensors / {s.label}",
                hardware_id="gazebo_fortress",
                level=level,
                message=message,
            )
            r = s.rate()
            age = s.age()
            status.values = [
                KeyValue(key="messages received", value=str(s.count)),
                KeyValue(key="rate (Hz)",          value=f"{r:.2f}"),
                KeyValue(key="expected rate (Hz)", value=str(s.expected_hz)),
                KeyValue(key="age (s)",            value=f"{age:.2f}" if math.isfinite(age) else "inf"),
                KeyValue(key="sample",             value=self._sample(key)),
            ]
            msg.status.append(status)

        # TF block
        level, message = self._classify_tf()
        tf_status = DiagnosticStatus(
            name="sim_sensors / TF   /tf + /tf_static",
            hardware_id="gazebo_fortress",
            level=level,
            message=message,
        )
        missing = sorted(REQUIRED_FRAMES - self.tf.seen)
        tf_status.values = [
            KeyValue(key="dynamic msgs",     value=str(self.tf.count_dynamic)),
            KeyValue(key="static msgs",      value=str(self.tf.count_static)),
            KeyValue(key="frames seen",      value=str(len(self.tf.seen))),
            KeyValue(key="missing required",
                     value=",".join(missing) if missing else "(none)"),
        ]
        msg.status.append(tf_status)

        self.diag_pub.publish(msg)

    def _classify(self, s):
        expected = s.expected_hz
        r = s.rate()
        age = s.age()

        if expected == 0:
            return DiagnosticStatus.OK, "disabled (no publisher seen for 5s+)"
        if s.count == 0:
            return DiagnosticStatus.ERROR, "no data received yet"
        if age > 2.0:
            return DiagnosticStatus.ERROR, f"stale: last msg {age:.1f}s ago"
        if r < expected * 0.5:
            return DiagnosticStatus.WARN, f"slow: {r:.1f} Hz (expect {expected})"
        if r > expected * 1.6:
            return DiagnosticStatus.WARN, f"fast: {r:.1f} Hz (expect {expected})"

        if s.content_check and s.last_msg is not None:
            try:
                result = s.content_check(s.last_msg)
            except Exception as e:  # noqa: BLE001
                return DiagnosticStatus.WARN, f"content check raised: {e}"
            if result is not None:
                lvl, m = result
                return lvl, f"{m} ({r:.1f} Hz)"

        return DiagnosticStatus.OK, f"OK @ {r:.1f} Hz"

    def _classify_tf(self):
        if self.tf.count_dynamic == 0 and self.tf.count_static == 0:
            return DiagnosticStatus.ERROR, "no /tf or /tf_static received"
        missing = REQUIRED_FRAMES - self.tf.seen
        if missing:
            return (DiagnosticStatus.ERROR,
                    f"missing required frames: {','.join(sorted(missing))}")
        return DiagnosticStatus.OK, f"all {len(REQUIRED_FRAMES)} required frames present"

    # -------- one-line sample for the rqt drilldown --------
    def _sample(self, key):
        s = self.stats[key]
        if s.last_msg is None:
            return "-"
        m = s.last_msg
        if key == "scan":
            n = len(m.ranges)
            valid = sum(1 for r in m.ranges if math.isfinite(r)
                        and m.range_min < r < m.range_max)
            return f"{n} rays, {valid} valid, R=[{m.range_min:.1f}..{m.range_max:.1f}]m"
        if key in ("scan_pc", "cam_pc"):
            return f"{m.width}x{m.height} pts, frame={m.header.frame_id}"
        if key == "imu":
            a, w = m.linear_acceleration, m.angular_velocity
            norm = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
            return (f"|a|={norm:.2f}  "
                    f"a=({a.x:+.2f},{a.y:+.2f},{a.z:+.2f}) m/s^2  "
                    f"w=({w.x:+.2f},{w.y:+.2f},{w.z:+.2f}) rad/s")
        if key == "gps":
            return (f"lat={m.latitude:.5f} lon={m.longitude:.5f} "
                    f"alt={m.altitude:.1f}m status={m.status.status}")
        if key in ("rgb", "depth"):
            return f"{m.width}x{m.height} encoding={m.encoding} frame={m.header.frame_id}"
        if key == "info":
            fx = m.k[0] if len(m.k) >= 1 else float("nan")
            return f"{m.width}x{m.height} fx={fx:.1f} frame={m.header.frame_id}"
        if key == "joint":
            return f"{len(m.name)} joints: {','.join(m.name[:4])}..."
        return ""

    # -------- duration mode: dump summary, exit --------
    def _on_duration_elapsed(self):
        self.get_logger().info("duration elapsed; printing summary")
        worst = self._print_summary()
        rclpy.shutdown()
        sys.exit(0 if worst <= DiagnosticStatus.WARN else 1)

    def _print_summary(self):
        rows = []
        worst = DiagnosticStatus.OK
        for key, s in self.stats.items():
            lvl, msg = self._classify(s)
            worst = max(worst, lvl)
            rows.append((self._level_str(lvl), s.label,
                         f"{s.rate():.1f}", str(s.expected_hz), msg))
        tf_lvl, tf_msg = self._classify_tf()
        worst = max(worst, tf_lvl)
        rows.append((self._level_str(tf_lvl), "TF /tf+/tf_static",
                     "-", "-", tf_msg))

        print()
        print(f"=== sensor_check summary (after {self.duration:.0f}s sim time) ===")
        w_lvl = max(len(r[0]) for r in rows)
        w_lab = max(len(r[1]) for r in rows)
        for lvl, lab, r, exp, m in rows:
            print(f"  {lvl:<{w_lvl}}  {lab:<{w_lab}}  "
                  f"rate={r:>6}/{exp:<3}  {m}")
        print(f"=== OVERALL: {self._level_str(worst)} ===")
        print()
        return worst

    @staticmethod
    def _level_str(lvl):
        return {DiagnosticStatus.OK:    "OK",
                DiagnosticStatus.WARN:  "WARN",
                DiagnosticStatus.ERROR: "ERROR",
                DiagnosticStatus.STALE: "STALE"}.get(lvl, str(lvl))


def main():
    # Strip ros-args before argparse sees them.
    argv = rclpy.utilities.remove_ros_args(args=sys.argv)[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=0.0,
                        help="run for N sim-seconds then print summary and "
                             "exit (0 = run forever, default)")
    args = parser.parse_args(argv)

    rclpy.init()
    node = SensorCheck(duration=args.duration)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except SystemExit:
        raise
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
