# -*- coding: utf-8 -*-
"""HI14R2-URT-100 integrated-USB IMU driver.

The installed hardware has no PPS/GPRMC wiring.  HI83 ``system_time_us`` is
used to reconstruct strict per-sample cadence on Jetson ``CLOCK_REALTIME``;
the four loose wires SGND/GND/RXD2/IO1 remain unconnected and insulated.
"""
import math
import subprocess
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Imu
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

from .hipnuc_frame import FrameParser
from . import hi83_decoder
from .time_sync import (
    DeviceTimeError,
    StampDiag,
    StampPolicy,
    check_chrony_source,
    check_chrony_tracking,
    sample_host_clocks,
)

try:
    import serial
except ImportError as e:  # 缺依赖时给出明确指引而不是栈回溯
    raise ImportError("需要 pyserial：sudo apt install python3-serial") from e


class _SerialStaleError(RuntimeError):
    """Recoverable absence of raw serial bytes beyond the fixed limit."""

    def __init__(self, age_s: float, limit_s: float):
        self.age_s = float(age_s)
        self.limit_s = float(limit_s)
        super().__init__(
            "serial byte stream stale for %.3f s (limit %.3f s)"
            % (self.age_s, self.limit_s))


class Hi14DriverNode(Node):

    def __init__(self):
        super().__init__("hi14_imu_driver")
        p = self.declare_parameter
        self.port = p("port", "/dev/imu_hi14").value
        self.baud = int(p("baud", 921600).value)
        self.frame_id = p("frame_id", "imu_link").value
        self.imu_topic = p("imu_topic", "/imu/data").value
        self.imu_qos_depth = int(p("imu_qos_depth", 256).value)
        if self.imu_qos_depth < 64:
            raise ValueError(
                "imu_qos_depth must be >=64 to absorb one USB read burst")
        stamp_source = p("stamp_source", "system_time").value
        drop_invalid = bool(p("drop_on_invalid_utc", True).value)
        device_time_max_gap_s = float(p("device_time_max_gap_s", 1.0).value)
        realtime_step_limit_ms = float(p("realtime_step_limit_ms", 5.0).value)
        host_clock_sample_max_span_ms = float(
            p("host_clock_sample_max_span_ms", 1.0).value)
        future_stamp_limit_ms = float(
            p("future_stamp_limit_ms", 50.0).value)
        rate_rejection_limit = int(p("rate_rejection_limit", 3).value)
        require_chrony_ready = bool(p("require_chrony_ready", True).value)
        chrony_system_time_limit_ms = float(
            p("chrony_system_time_limit_ms", 10.0).value)
        chrony_last_offset_limit_ms = float(
            p("chrony_last_offset_limit_ms", 10.0).value)
        chrony_tracking_timeout_s = float(
            p("chrony_tracking_timeout_s", 3.0).value)
        chrony_source_name = str(p("chrony_source_name", "NMEA").value)
        chrony_source_max_last_rx_s = float(
            p("chrony_source_max_last_rx_s", 60.0).value)
        expected_period_us = int(p("expected_period_us", 2000).value)
        self.relative_time_calibrated = bool(
            p("relative_time_calibrated", False).value)
        self.diag_period = float(p("diag_period_s", 5.0).value)
        self.serial_stale_timeout_s = float(
            p("serial_stale_timeout_s", 0.25).value)
        if not math.isfinite(self.serial_stale_timeout_s) or self.serial_stale_timeout_s <= 0.0:
            raise ValueError("serial_stale_timeout_s must be finite and > 0")
        self.serial_reopen_delay_s = float(p("serial_reopen_delay_s", 0.0).value)
        if not math.isfinite(self.serial_reopen_delay_s) or self.serial_reopen_delay_s < 0.0:
            raise ValueError("serial_reopen_delay_s must be finite and >= 0")
        self.dump_frames = int(p("debug_dump_frames", 0).value)
        self.reconnect_period = float(p("reconnect_period_s", 2.0).value)
        self.gyr_var = float(p("gyr_var", 1.0e-6).value)
        self.acc_var = float(p("acc_var", 1.0e-3).value)
        self.ori_var = float(p("ori_var", 1.0e-2).value)
        self.publish_orientation = bool(p("publish_orientation", True).value)

        if (self.has_parameter("use_sim_time") and
                bool(self.get_parameter("use_sim_time").value)):
            raise RuntimeError(
                "HI14 hardware driver rejects use_sim_time=true")

        self.chrony_system_time_ms = None
        self.chrony_last_offset_ms = None
        self.chrony_source_state = None
        self.chrony_source_reach = None
        self.chrony_source_last_rx_s = None
        if stamp_source == "system_time" and require_chrony_ready:
            try:
                sources = subprocess.run(
                    ["chronyc", "sources", "-n"], check=True,
                    capture_output=True, text=True,
                    timeout=chrony_tracking_timeout_s)
                (self.chrony_source_state, self.chrony_source_reach,
                 self.chrony_source_last_rx_s) = check_chrony_source(
                    sources.stdout, chrony_source_name,
                    chrony_source_max_last_rx_s)
                tracking = subprocess.run(
                    ["chronyc", "tracking"], check=True, capture_output=True,
                    text=True, timeout=chrony_tracking_timeout_s)
                (self.chrony_system_time_ms,
                 self.chrony_last_offset_ms) = check_chrony_tracking(
                    tracking.stdout, chrony_system_time_limit_ms,
                    chrony_last_offset_limit_ms)
            except (DeviceTimeError, OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(
                    "Chrony startup gate failed before IMU publication: %s"
                    % exc) from exc
            self.get_logger().info(
                "Chrony startup gate PASS: source=%s%s reach=%o "
                "last_rx=%.1fs system_time=%+.3fms last_offset=%+.3fms"
                % (self.chrony_source_state, chrony_source_name,
                   self.chrony_source_reach, self.chrony_source_last_rx_s,
                   self.chrony_system_time_ms, self.chrony_last_offset_ms))

        self.stamp_source = stamp_source
        self.policy = StampPolicy(
            stamp_source, drop_invalid, device_time_max_gap_s,
            realtime_step_limit_ms, expected_period_us,
            host_clock_sample_max_span_ms, future_stamp_limit_ms,
            rate_rejection_limit)
        self.parser = FrameParser()
        self.diag = StampDiag()
        self._decode_errors = 0
        self._other_tags = {}
        self._len_warned = False
        self._sync_warned_ns = 0
        self._dumped = 0
        self._time_fault = None
        self._last_time_fault = None
        self._time_fault_dropped = 0
        self._device_time_gap_dropped = 0
        self._crc_gap_reanchors = 0
        self._host_clock_sample_faults = 0
        self._worker_fault = None
        self._serial_stale_events = 0
        self._serial_stale_active = False
        self._serial_stale_reopens = 0
        self._last_serial_stale_age_s = 0.0
        self._crc_errors_at_last_valid_frame = 0
        self._last_serial_data_monotonic_ns = time.monotonic_ns()
        self._last_valid_frame_monotonic_ns = time.monotonic_ns()

        imu_qos = QoSProfile(
            history=qos_profile_sensor_data.history,
            depth=self.imu_qos_depth,
            reliability=qos_profile_sensor_data.reliability,
            durability=qos_profile_sensor_data.durability,
        )
        self.pub_imu = self.create_publisher(Imu, self.imu_topic, imu_qos)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(self.diag_period, self._on_diag_timer)

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serial_loop, daemon=True)
        self._thread.start()
        self.get_logger().info(
            "HI14 driver: port=%s baud=%d stamp_source=%s "
            "drop_on_invalid_utc=%s imu_qos=BestEffort/KeepLast(%d) "
            "serial_stale_timeout_s=%.3f serial_reopen_delay_s=%.3f"
            % (self.port, self.baud, stamp_source, drop_invalid,
               self.imu_qos_depth, self.serial_stale_timeout_s, self.serial_reopen_delay_s))

    # ------------------------------------------------------------- serial
    def _serial_loop(self):
        try:
            self._serial_loop_impl()
        except Exception as exc:
            if self._stop.is_set() or not rclpy.ok():
                return
            self._worker_fault = "%s: %s" % (type(exc).__name__, exc)
            self._stop.set()
            self.get_logger().fatal(
                "HI14 serial worker failed; publication stopped and node exits: %s"
                % self._worker_fault)
            rclpy.shutdown()

    def _serial_loop_impl(self):
        while not self._stop.is_set() and rclpy.ok():
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.05)
            except (serial.SerialException, OSError) as e:
                self.get_logger().warn(
                    "打开 %s 失败（%s），%.1fs 后重试" % (self.port, e, self.reconnect_period),
                    throttle_duration_sec=10.0)
                if self._stop.wait(self.reconnect_period):
                    return
                continue
            self.get_logger().info("串口已打开：%s @ %d" % (self.port, self.baud))
            self._last_serial_data_monotonic_ns = time.monotonic_ns()
            self._last_valid_frame_monotonic_ns = time.monotonic_ns()
            try:
                while not self._stop.is_set() and rclpy.ok():
                    data = ser.read(4096)
                    if not data:
                        self._raise_if_serial_stale(time.monotonic_ns())
                        continue
                    if self._serial_stale_active:
                        self._serial_stale_active = False
                        self.get_logger().info("HI14 raw serial bytes resumed")
                    self._last_serial_data_monotonic_ns = time.monotonic_ns()
                    try:
                        (arrival_realtime_ns, arrival_monotonic_ns,
                         host_clock_sample_span_ns) = sample_host_clocks()
                    except DeviceTimeError as exc:
                        payloads = self.parser.feed(data)
                        samples = self._decode_payloads(payloads)
                        if samples:
                            self._last_valid_frame_monotonic_ns = (
                                time.monotonic_ns())
                        self._host_clock_sample_faults += 1
                        self._recover_runtime_time_fault(samples, exc)
                        continue
                    self._last_serial_data_monotonic_ns = (
                        arrival_monotonic_ns)
                    payloads = self.parser.feed(data)
                    if self._stop.is_set() or not rclpy.ok():
                        return
                    try:
                        self._handle_payload_batch(
                            payloads, arrival_realtime_ns,
                            arrival_monotonic_ns,
                            host_clock_sample_span_ns)
                        self._raise_if_serial_stale(arrival_monotonic_ns)
                    except Exception:
                        if self._stop.is_set() or not rclpy.ok():
                            return  # 关停竞态：发布器已销毁，静默退出
                        raise
            except _SerialStaleError as e:
                self._serial_stale_reopens += 1
                self._last_serial_stale_age_s = e.age_s
                self.get_logger().error(
                    "%s; closing and reopening serial while the HI14 node "
                    "stays alive" % e)
            except (serial.SerialException, OSError) as e:
                self.get_logger().error("串口异常断开：%s，尝试重连" % e)
            finally:
                try:
                    ser.close()
                except Exception:
                    pass

    def _raise_if_serial_stale(self, now_monotonic_ns: int):
        age_s = ((now_monotonic_ns - self._last_serial_data_monotonic_ns)
                 * 1.0e-9)
        if age_s <= self.serial_stale_timeout_s:
            return
        if not self._serial_stale_active:
            self._serial_stale_active = True
            self._serial_stale_events += 1
            self._last_serial_stale_age_s = age_s
            if age_s < self.serial_stale_timeout_s + self.serial_reopen_delay_s:
                self.get_logger().error(
                    "serial byte stream stale for %.3f s; keeping port open until %.3f s of silence"
                    % (age_s, self.serial_stale_timeout_s + self.serial_reopen_delay_s))
        if age_s >= self.serial_stale_timeout_s + self.serial_reopen_delay_s:
            raise _SerialStaleError(age_s, self.serial_stale_timeout_s + self.serial_reopen_delay_s)

    # ------------------------------------------------------------ payload
    def _decode_payload(self, payload: bytes):
        if self._dumped < self.dump_frames:
            self._dumped += 1
            self.get_logger().info(
                "[frame dump %d/%d] len=%d\n%s"
                % (self._dumped, self.dump_frames, len(payload),
                   hi83_decoder.hexdump(payload)))
        if not payload or payload[0] != hi83_decoder.TAG:
            tag = payload[0] if payload else -1
            if tag not in self._other_tags:
                self._other_tags[tag] = 0
                self.get_logger().warn(
                    "收到非 0x83 数据包 tag=0x%02x（仅提示一次）——检查 LOG 配置"
                    "（应只开 HI83）" % tag)
            self._other_tags[tag] += 1
            return None
        if not self._len_warned and len(payload) != hi83_decoder.FULL_LEN:
            self._len_warned = True
            self.get_logger().warn(
                "0x83 实际载荷 %dB ≠ 假定表 %dB —— 字段偏移表需要按手册核对！"
                "（README「offset 核对」；此告警只出现一次）"
                % (len(payload), hi83_decoder.FULL_LEN))
        try:
            s = hi83_decoder.decode(payload)
        except hi83_decoder.DecodeError as e:
            self._decode_errors += 1
            self.get_logger().warn("0x83 解码失败：%s" % e, throttle_duration_sec=5.0)
            return None

        return s

    def _decode_payloads(self, payloads):
        samples = []
        for payload in payloads:
            sample = self._decode_payload(payload)
            if sample is not None:
                samples.append(sample)
        return samples

    def _recover_runtime_time_fault(self, samples, exc,
                                    crc_discarded=False):
        """Drop one timestamp-fault batch and keep the source recoverable."""
        reason = str(exc)
        self._time_fault = reason
        self.policy.device_mapper.discard_fault_batch(
            [sample.system_time_us for sample in samples], reason=reason)
        self._last_time_fault = reason
        self._time_fault_dropped += len(samples)
        if reason.startswith("system_time_us gap="):
            self._device_time_gap_dropped += len(samples)
            if crc_discarded:
                self._crc_gap_reanchors += 1
        self._crc_errors_at_last_valid_frame = self.parser.crc_errors
        self._time_fault = None
        self.get_logger().error(
            "HI14 timestamp fault; dropped %d decoded sample(s), armed "
            "next-batch re-anchor, and node/capture continue: %s"
            % (len(samples), reason),
            throttle_duration_sec=5.0)

    def _handle_payload_batch(self, payloads, arrival_realtime_ns: int,
                              arrival_monotonic_ns: int,
                              host_clock_sample_span_ns: int):
        samples = self._decode_payloads(payloads)
        if not samples:
            return
        self._last_valid_frame_monotonic_ns = arrival_monotonic_ns
        try:
            stamps = self.policy.stamp_batch(
                samples, arrival_realtime_ns, arrival_monotonic_ns,
                host_clock_sample_span_ns)
        except DeviceTimeError as exc:
            crc_discarded = (
                self.parser.crc_errors >
                self._crc_errors_at_last_valid_frame)
            self._recover_runtime_time_fault(
                samples, exc, crc_discarded=crc_discarded)
            return
        for sample, (stamp_ns, source) in zip(samples, stamps):
            self._publish_sample(sample, stamp_ns, source,
                                 arrival_realtime_ns)
        self._crc_errors_at_last_valid_frame = self.parser.crc_errors

    def _publish_sample(self, s, stamp_ns, source: str, arrival_ns: int):

        self.diag.add(arrival_ns, stamp_ns, source, s.utc_synced)
        if stamp_ns is None:
            # UTC 未同步且策略为丢弃：限频告警提示 bit11 状态
            if arrival_ns - self._sync_warned_ns > 5_000_000_000:
                self._sync_warned_ns = arrival_ns
                self.get_logger().warn(
                    "UTC兼容模式不可用，样本丢弃中；当前无PPS硬件应使用"
                    "stamp_source=system_time，不要临时增加PPS/GPRMC接线")
            return
        if source == "arrival_fallback":
            self.get_logger().warn(
                "UTC 不可用，退化用到达时刻打戳（精度降级）",
                throttle_duration_sec=10.0)

        msg = Imu()
        msg.header.stamp.sec = stamp_ns // 1_000_000_000
        msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
        msg.header.frame_id = self.frame_id
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = s.gyr
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = s.acc
        for i in range(3):
            msg.angular_velocity_covariance[i * 4] = self.gyr_var
            msg.linear_acceleration_covariance[i * 4] = self.acc_var
        w, x, y, z = s.quat_wxyz
        quat_norm = w * w + x * x + y * y + z * z
        if self.publish_orientation and quat_norm > 0.5:
            msg.orientation.w, msg.orientation.x = w, x
            msg.orientation.y, msg.orientation.z = y, z
            for i in range(3):
                msg.orientation_covariance[i * 4] = self.ori_var
        else:
            msg.orientation_covariance[0] = -1.0  # REP-145：无姿态
        self.pub_imu.publish(msg)

    # --------------------------------------------------------------- diag
    def _on_diag_timer(self):
        now_monotonic_ns = time.monotonic_ns()
        serial_data_age_s = max(
            0.0, (now_monotonic_ns -
                  self._last_serial_data_monotonic_ns) * 1.0e-9)
        valid_frame_age_s = max(
            0.0, (now_monotonic_ns -
                  self._last_valid_frame_monotonic_ns) * 1.0e-9)
        line = self.diag.report(self.parser.frames_ok, self.parser.crc_errors,
                                self.parser.resyncs)
        if self.stamp_source == "system_time":
            line += " | " + self.policy.device_mapper.report()
            if not self.relative_time_calibrated:
                line += " | relative_time=UN-CALIBRATED"
        if self._decode_errors:
            line += " decode_err=%d" % self._decode_errors
        if self._time_fault_dropped:
            line += " time_fault_drop=%d" % self._time_fault_dropped
        if self._device_time_gap_dropped:
            line += " device_time_gap_drop=%d" % (
                self._device_time_gap_dropped)
        mapper = self.policy.device_mapper
        if mapper.fault_events:
            line += (" time_fault_events=%d time_fault_batches=%d "
                     "reanchors_armed=%d reanchors_completed=%d "
                     "last_time_fault=%s"
                     % (mapper.fault_events, mapper.fault_batches,
                        mapper.fault_reanchors, mapper.completed_reanchors,
                        mapper.last_fault_reason or "n/a"))
        if self._serial_stale_events:
            line += " serial_stale=%d last=%.3fs" % (
                self._serial_stale_events, self._last_serial_stale_age_s)
        self.get_logger().info(line)

        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        st = DiagnosticStatus(name="hi14_imu_driver", hardware_id=self.port)
        device_time_gap_events = (
            mapper.gap_events
            if self.stamp_source == "system_time" else 0)
        if self._worker_fault is not None or self._time_fault is not None or self._serial_stale_active:
            st.level = DiagnosticStatus.ERROR
        elif (not self.parser.frames_ok or
              (self.stamp_source == "system_time" and
               not self.relative_time_calibrated) or
              self.parser.crc_errors or device_time_gap_events or
              mapper.fault_events or
              self._serial_stale_events):
            st.level = DiagnosticStatus.WARN
        else:
            st.level = DiagnosticStatus.OK
        st.message = line
        st.values.append(KeyValue(key="stamp_source", value=self.stamp_source))
        st.values.append(KeyValue(
            key="imu_qos_depth", value=str(self.imu_qos_depth)))
        st.values.append(KeyValue(
            key="relative_time_calibrated",
            value=str(self.relative_time_calibrated).lower()))
        st.values.append(KeyValue(
            key="time_fault", value=self._time_fault or ""))
        st.values.append(KeyValue(
            key="last_time_fault", value=self._last_time_fault or ""))
        st.values.append(KeyValue(
            key="time_fault_policy",
            value="drop_batch_reanchor_continue"))
        st.values.append(KeyValue(
            key="time_fault_events", value=str(mapper.fault_events)))
        st.values.append(KeyValue(
            key="time_fault_batches", value=str(mapper.fault_batches)))
        st.values.append(KeyValue(
            key="time_fault_dropped",
            value=str(self._time_fault_dropped)))
        st.values.append(KeyValue(
            key="time_fault_reanchors",
            value=str(mapper.completed_reanchors)))
        st.values.append(KeyValue(
            key="time_fault_reanchors_armed",
            value=str(mapper.fault_reanchors)))
        st.values.append(KeyValue(
            key="device_time_reset_events", value=str(mapper.reset_events)))
        st.values.append(KeyValue(
            key="device_time_duplicate_events",
            value=str(mapper.duplicate_events)))
        st.values.append(KeyValue(
            key="host_clock_sample_faults",
            value=str(self._host_clock_sample_faults)))
        st.values.append(KeyValue(
            key="device_time_gap_dropped",
            value=str(self._device_time_gap_dropped)))
        st.values.append(KeyValue(
            key="serial_worker_alive",
            value=str(self._thread.is_alive()).lower()))
        st.values.append(KeyValue(
            key="serial_worker_fault", value=self._worker_fault or ""))
        st.values.append(KeyValue(
            key="crc_discard_policy", value="drop_bad_frame_continue"))
        st.values.append(KeyValue(
            key="device_time_gap_policy",
            value="record_forward_gap_continue"))
        st.values.append(KeyValue(
            key="device_time_gap_events",
            value=str(device_time_gap_events)))
        st.values.append(KeyValue(
            key="crc_gap_reanchors",
            value=str(self._crc_gap_reanchors)))
        st.values.append(KeyValue(
            key="device_time_gap_reanchors",
            value=str(mapper.gap_reanchors)))
        st.values.append(KeyValue(
            key="parser_resyncs", value=str(self.parser.resyncs)))
        st.values.append(KeyValue(
            key="serial_stale_timeout_s",
            value="%.6f" % self.serial_stale_timeout_s))
        st.values.append(KeyValue(
            key="serial_stale_basis", value="raw_serial_bytes"))
        st.values.append(KeyValue(
            key="serial_stale_policy", value=("delayed_reopen_serial_continue"
                                            if self.serial_reopen_delay_s else "reopen_serial_continue")))
        st.values.append(KeyValue(
            key="serial_reopen_delay_s", value="%.6f" % self.serial_reopen_delay_s))
        st.values.append(KeyValue(
            key="serial_stale_active", value=str(self._serial_stale_active).lower()))
        st.values.append(KeyValue(
            key="serial_stale_reopens", value=str(self._serial_stale_reopens)))
        st.values.append(KeyValue(
            key="serial_stale_events", value=str(self._serial_stale_events)))
        st.values.append(KeyValue(
            key="last_serial_stale_age_s",
            value="%.6f" % self._last_serial_stale_age_s))
        st.values.append(KeyValue(
            key="serial_data_age_s", value="%.6f" % serial_data_age_s))
        st.values.append(KeyValue(
            key="valid_frame_age_s", value="%.6f" % valid_frame_age_s))
        st.values.append(KeyValue(
            key="chrony_system_time_ms",
            value=("n/a" if self.chrony_system_time_ms is None else
                   "%.6f" % self.chrony_system_time_ms)))
        st.values.append(KeyValue(
            key="chrony_last_offset_ms",
            value=("n/a" if self.chrony_last_offset_ms is None else
                   "%.6f" % self.chrony_last_offset_ms)))
        st.values.append(KeyValue(
            key="chrony_source_state",
            value=self.chrony_source_state or "n/a"))
        st.values.append(KeyValue(
            key="chrony_source_reach",
            value=("n/a" if self.chrony_source_reach is None else
                   "%o" % self.chrony_source_reach)))
        st.values.append(KeyValue(
            key="chrony_source_last_rx_s",
            value=("n/a" if self.chrony_source_last_rx_s is None else
                   "%.3f" % self.chrony_source_last_rx_s)))
        st.values.append(KeyValue(key="crc_errors", value=str(self.parser.crc_errors)))
        st.values.append(KeyValue(key="decode_errors", value=str(self._decode_errors)))
        st.values.append(KeyValue(key="dropped_total", value=str(self.diag.total_dropped)))
        arr.status.append(st)
        self.pub_diag.publish(arr)

    def destroy_node(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Hi14DriverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
