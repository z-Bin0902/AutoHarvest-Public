# -*- coding: utf-8 -*-
"""IMU source-timeline and visible-delivery checker.

订阅 /imu/data，硬检验源时戳的严格单调、约2ms周期和可见交付缺口；同时统计
``subscriber arrival - header.stamp``。正向延迟/抖动在USB批读下只作为
观测项，但时戳超前当前时间超过明确限值属于硬故障。
在当前无 PPS 的 ``system_time`` 模式下，这只观测驱动到订阅者的 ROS 交付及
软件时间映射残差；不能证明 IMU 采样时刻、LiDAR-IMU 偏移或硬同步精度。

用法：
  ros2 run hipnuc_hi14_driver check_imu_stamp --ros-args -p duration_s:=600.0
退出码：0=检查器可见的源时戳时间轴完整，1=不完整，2=无数据。
退出码 0 不是LiDAR-IMU同步验收。
"""
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Imu


def classify_stamp_delta(delta_ns: int, expected_period_us: float,
                         tolerance_us: float):
    """Classify one observed header-stamp delta without hiding loss."""
    if delta_ns <= 0:
        return "nonmonotonic", delta_ns * 1e-3, 0
    delta_us = delta_ns * 1e-3
    if delta_us < expected_period_us - tolerance_us:
        return "short", delta_us, 0
    if delta_us > expected_period_us + tolerance_us:
        estimated_missing = max(
            1, int(round(delta_us / expected_period_us)) - 1)
        return "gap", delta_us, estimated_missing
    return "nominal", delta_us, 0


def is_future_stamp_violation(arrival_minus_stamp_ms: float,
                              future_stamp_limit_ms: float) -> bool:
    """Return true when a header stamp is unacceptably ahead of arrival."""
    if future_stamp_limit_ms <= 0.0:
        raise ValueError("future_stamp_limit_ms must be > 0")
    return arrival_minus_stamp_ms < -future_stamp_limit_ms


def checker_contract_ok(nonmono: int, short_events: int, gap_events: int,
                        future_events: int) -> bool:
    return (nonmono == 0 and short_events == 0 and gap_events == 0 and
            future_events == 0)


class StampChecker(Node):

    def __init__(self):
        super().__init__("check_imu_stamp")
        self.topic = self.declare_parameter("topic", "/imu/data").value
        self.duration = float(self.declare_parameter("duration_s", 60.0).value)
        self.qos_depth = int(self.declare_parameter("qos_depth", 256).value)
        self.expected_period_us = float(
            self.declare_parameter("expected_period_us", 2000.0).value)
        self.period_tolerance_us = float(
            self.declare_parameter("period_tolerance_us", 500.0).value)
        self.future_stamp_limit_ms = float(
            self.declare_parameter("future_stamp_limit_ms", 50.0).value)
        # Retain old CLI names as observation-only compatibility parameters.
        self.declare_parameter("std_limit_ms", 0.5)
        self.declare_parameter("drift_limit_ms", 1.0)
        if self.qos_depth < 64:
            raise ValueError(
                "qos_depth must be >=64 to absorb one USB read burst")
        if (self.expected_period_us <= 0 or self.period_tolerance_us < 0 or
                self.period_tolerance_us >= self.expected_period_us):
            raise ValueError(
                "expected_period_us/tolerance must define a positive interval")
        if self.future_stamp_limit_ms <= 0.0:
            raise ValueError("future_stamp_limit_ms must be > 0")
        self.t_rel = []
        self.off_ms = []
        self.period_us = []
        self.t_start = None
        self.nonmono = 0
        self.short_period_events = 0
        self.delivery_gap_events = 0
        self.estimated_missing = 0
        self.future_stamp_events = 0
        self.last_stamp = None
        imu_qos = QoSProfile(
            history=qos_profile_sensor_data.history,
            depth=self.qos_depth,
            reliability=qos_profile_sensor_data.reliability,
            durability=qos_profile_sensor_data.durability,
        )
        self.create_subscription(Imu, self.topic, self._cb, imu_qos)
        self.create_timer(1.0, self._tick)
        self.get_logger().info(
            "采样 %.0fs @ %s，QoS=BestEffort/KeepLast(%d) ..."
            % (self.duration, self.topic, self.qos_depth))

    def _cb(self, msg: Imu):
        now_ns = self.get_clock().now().nanoseconds
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self.last_stamp is not None:
            kind, delta_us, missing = classify_stamp_delta(
                stamp_ns - self.last_stamp,
                self.expected_period_us,
                self.period_tolerance_us)
            if kind == "nonmonotonic":
                self.nonmono += 1
            else:
                self.period_us.append(delta_us)
                if kind == "short":
                    self.short_period_events += 1
                elif kind == "gap":
                    self.delivery_gap_events += 1
                    self.estimated_missing += missing
                self.last_stamp = stamp_ns
        else:
            self.last_stamp = stamp_ns
        if self.t_start is None:
            self.t_start = now_ns
        self.t_rel.append((now_ns - self.t_start) * 1e-9)
        offset_ms = (now_ns - stamp_ns) * 1e-6
        self.off_ms.append(offset_ms)
        if is_future_stamp_violation(offset_ms, self.future_stamp_limit_ms):
            self.future_stamp_events += 1

    def _tick(self):
        if self.t_start is None:
            return
        if (self.get_clock().now().nanoseconds - self.t_start) * 1e-9 >= self.duration:
            raise SystemExit(self.finish())

    def finish(self) -> int:
        n = len(self.off_ms)
        if n < 100:
            print("FAIL: 样本不足（n=%d）——驱动没在发？" % n)
            return 2
        mean = sum(self.off_ms) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in self.off_ms) / (n - 1))
        tm = sum(self.t_rel) / n
        denom = sum((t - tm) ** 2 for t in self.t_rel)
        slope = (sum((t - tm) * (o - mean) for t, o in zip(self.t_rel, self.off_ms)) / denom
                 if denom > 0 else 0.0)
        span_min = (self.t_rel[-1] - self.t_rel[0]) / 60.0
        drift_total = slope * 60.0 * span_min
        rate = n / (self.t_rel[-1] - self.t_rel[0]) if self.t_rel[-1] > self.t_rel[0] else 0.0
        ordered_periods = sorted(self.period_us)
        period_sum_us = sum(self.period_us)
        source_rate = (len(self.period_us) / (period_sum_us * 1e-6)
                       if period_sum_us > 0 else 0.0)
        if ordered_periods:
            p95_index = max(0, math.ceil(0.95 * len(ordered_periods)) - 1)
            min_period = ordered_periods[0]
            median_period = ordered_periods[len(ordered_periods) // 2]
            p95_period = ordered_periods[p95_index]
            max_period = ordered_periods[-1]
        else:
            min_period = median_period = p95_period = max_period = math.nan
        print("=" * 64)
        print("样本 n=%d callback_rate=%.1fHz source_rate=%.1fHz 时长=%.1fmin"
              % (n, rate, source_rate, span_min))
        print("offset(arrival-stamp): mean=%.3fms std=%.3fms min=%.3f max=%.3f"
              % (mean, std, min(self.off_ms), max(self.off_ms)))
        print("漂移: %.4f ms/min，全程累计 %.3f ms" % (slope * 60.0, drift_total))
        print("正向到达延迟/抖动: OBSERVATION_ONLY（USB批读/DDS/executor）")
        print("未来时戳硬门: events=%d limit=%.3fms min_offset=%.3fms"
              % (self.future_stamp_events, self.future_stamp_limit_ms,
                 min(self.off_ms)))
        print("源时戳周期(us): min=%.3f median=%.3f p95=%.3f max=%.3f"
              % (min_period, median_period, p95_period, max_period))
        print("时戳非单调次数: %d" % self.nonmono)
        print("短周期事件: %d；可见交付gap事件: %d；估计缺样: %d"
              % (self.short_period_events, self.delivery_gap_events,
                 self.estimated_missing))
        ok = checker_contract_ok(
            self.nonmono, self.short_period_events,
            self.delivery_gap_events, self.future_stamp_events)
        print("源时戳/可见交付时间轴: %s（期望 %.0f±%.0fus，严格单调，零gap）"
              % ("PASS" if ok else "FAIL", self.expected_period_us,
                 self.period_tolerance_us))
        print("同步结论: NOT_EVALUATED（需 LiDAR 运动与 IMU gyro 相关性标定）")
        print("=" * 64)
        return 0 if ok else 1


def main(args=None):
    rclpy.init(args=args)
    node = StampChecker()
    code = 0
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit) as e:
        if isinstance(e, SystemExit) and e.code is not None:
            code = int(e.code)
        elif isinstance(e, KeyboardInterrupt):
            code = node.finish()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
