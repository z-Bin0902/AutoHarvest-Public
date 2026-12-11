#!/usr/bin/env python3
"""Publish gpsd RMC and MS-6T11 binary NAV with dual-clock evidence."""

import socket
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation as _rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
import serial

from autohar_gnss_driver.gnss_protocol import (
    NavStreamParser,
    decode_nav,
    decode_rmc,
)
from autohar_data_capture_interfaces.msg import GnssNav, GnssRaw, GnssRmc


def _set_time(target, timestamp_ns):
    target.sec = int(timestamp_ns // 1_000_000_000)
    target.nanosec = int(timestamp_ns % 1_000_000_000)


class GnssReceiver(Node):
    def __init__(self):
        super().__init__('autohar_gnss_receiver')
        p = self.declare_parameter
        self.nav_device = str(p('nav_device', '/dev/gnss_nav').value)
        self.nav_baud = int(p('nav_baud', 460800).value)
        self.gpsd_host = str(p('gpsd_host', '127.0.0.1').value)
        self.gpsd_port = int(p('gpsd_port', 2947).value)
        self.rmc_source = str(p('rmc_source', '/dev/gnss_com2').value)
        self.rmc_baud = int(p('rmc_baud', 115200).value)
        self.reconnect_s = float(p('reconnect_s', 1.0).value)
        gnss_qos = QoSProfile(depth=256)
        gnss_qos.reliability = ReliabilityPolicy.RELIABLE
        self.nav_pub = self.create_publisher(
            GnssNav, '/gnss/nav', gnss_qos)
        self.raw_pub = self.create_publisher(
            GnssRaw, '/gnss/nav/raw', gnss_qos)
        self.rmc_pub = self.create_publisher(
            GnssRmc, '/gnss/rmc', gnss_qos)
        self.diag_pub = self.create_publisher(
            DiagnosticArray, '/diagnostics', 10)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._nav_sequence = 0
        self._raw_sequence = 0
        self._rmc_sequence = 0
        self._nav_bytes = 0
        self._nav_discarded = 0
        self._nav_errors = 0
        self._rmc_errors = 0
        self._last_nav_mono_ns = 0
        self._last_rmc_mono_ns = 0
        self._nav_connected = False
        self._gpsd_connected = False
        self._workers = [
            threading.Thread(
                target=self._nav_loop, name='gnss-nav', daemon=True),
            threading.Thread(
                target=self._gpsd_loop, name='gnss-rmc', daemon=True),
        ]
        for worker in self._workers:
            worker.start()
        self.create_timer(1.0, self._publish_diagnostics)
        self.get_logger().info(
            'GNSS receiver NAV=%s@%d gpsd=%s:%d RMC-source=%s@%d '
            '(dual antenna; NAV CRC intentionally not evaluated)' % (
                self.nav_device, self.nav_baud, self.gpsd_host,
                self.gpsd_port, self.rmc_source, self.rmc_baud))

    def _sleep_retry(self):
        self._stop.wait(self.reconnect_s)

    def _nav_loop(self):
        parser = NavStreamParser()
        while not self._stop.is_set() and rclpy.ok():
            try:
                with serial.Serial(
                        self.nav_device, self.nav_baud, timeout=0.1,
                        bytesize=8, parity='N', stopbits=1,
                        rtscts=False, xonxoff=False) as stream:
                    with self._lock:
                        self._nav_connected = True
                    while not self._stop.is_set() and rclpy.ok():
                        data = stream.read(4096)
                        if not data:
                            continue
                        realtime_ns = time.time_ns()
                        monotonic_ns = time.monotonic_ns()
                        self._publish_raw(data, realtime_ns, monotonic_ns)
                        frames = parser.feed(data)
                        with self._lock:
                            self._nav_bytes += len(data)
                            self._nav_discarded = parser.discarded_bytes
                        for frame in frames:
                            try:
                                decoded = decode_nav(frame)
                                self._publish_nav(
                                    frame, decoded, realtime_ns, monotonic_ns)
                            except Exception as exc:
                                with self._lock:
                                    self._nav_errors += 1
                                self.get_logger().error(
                                    'NAV frame decode failed: %s' % exc)
            except _rclpy.RCLError:
                if self._stop.is_set() or not rclpy.ok():
                    break
                raise
            except (OSError, serial.SerialException) as exc:
                if not self._stop.is_set():
                    self.get_logger().error(
                        'NAV serial unavailable: %s' % exc,
                        throttle_duration_sec=5.0)
            finally:
                with self._lock:
                    self._nav_connected = False
            self._sleep_retry()

    def _publish_raw(self, data, realtime_ns, monotonic_ns):
        self._raw_sequence += 1
        msg = GnssRaw()
        _set_time(msg.header.stamp, realtime_ns)
        msg.header.frame_id = 'gnss_nav'
        msg.sequence = self._raw_sequence
        msg.source_device = self.nav_device
        msg.baud = self.nav_baud
        msg.receive_monotonic_ns = monotonic_ns
        msg.data = list(data)
        self.raw_pub.publish(msg)

    def _publish_nav(self, frame, values, realtime_ns, monotonic_ns):
        self._nav_sequence += 1
        msg = GnssNav()
        stamp_ns = (values['source_time_ns']
                    if values['source_time_valid'] else realtime_ns)
        _set_time(msg.header.stamp, stamp_ns)
        msg.header.frame_id = 'gnss_dual_antenna'
        msg.sequence = self._nav_sequence
        msg.source_device = self.nav_device
        msg.baud = self.nav_baud
        msg.raw_packet = list(frame)
        _set_time(msg.receive_realtime, realtime_ns)
        msg.receive_monotonic_ns = monotonic_ns
        for key, value in values.items():
            if key != 'source_time_ns':
                setattr(msg, key, value)
        self.nav_pub.publish(msg)
        with self._lock:
            self._last_nav_mono_ns = monotonic_ns

    def _gpsd_loop(self):
        watch = b'?WATCH={"enable":true,"json":false,"nmea":true}\n'
        while not self._stop.is_set() and rclpy.ok():
            try:
                with socket.create_connection(
                        (self.gpsd_host, self.gpsd_port), timeout=2.0) as sock:
                    sock.settimeout(0.5)
                    sock.sendall(watch)
                    with self._lock:
                        self._gpsd_connected = True
                    buffer = bytearray()
                    while not self._stop.is_set() and rclpy.ok():
                        try:
                            data = sock.recv(4096)
                        except socket.timeout:
                            continue
                        if not data:
                            raise ConnectionError('gpsd closed connection')
                        realtime_ns = time.time_ns()
                        monotonic_ns = time.monotonic_ns()
                        buffer.extend(data)
                        while b'\n' in buffer:
                            raw, _, remainder = buffer.partition(b'\n')
                            buffer = bytearray(remainder)
                            line = raw.decode(
                                'ascii', errors='replace').strip()
                            if line.startswith(('$GNRMC,', '$GPRMC,')):
                                self._publish_rmc(
                                    line, realtime_ns, monotonic_ns)
            except _rclpy.RCLError:
                if self._stop.is_set() or not rclpy.ok():
                    break
                raise
            except (OSError, ConnectionError) as exc:
                if not self._stop.is_set():
                    self.get_logger().error(
                        'gpsd RMC stream unavailable: %s' % exc,
                        throttle_duration_sec=5.0)
            finally:
                with self._lock:
                    self._gpsd_connected = False
            self._sleep_retry()

    def _publish_rmc(self, sentence, realtime_ns, monotonic_ns):
        try:
            values = decode_rmc(sentence)
        except Exception as exc:
            with self._lock:
                self._rmc_errors += 1
            self.get_logger().error('RMC parse failed: %s' % exc)
            return
        self._rmc_sequence += 1
        msg = GnssRmc()
        stamp_ns = (values['source_time_ns']
                    if values['source_time_valid'] else realtime_ns)
        _set_time(msg.header.stamp, stamp_ns)
        msg.header.frame_id = 'gnss_com2'
        msg.sequence = self._rmc_sequence
        msg.source_device = self.rmc_source
        msg.baud = self.rmc_baud
        msg.raw_sentence = sentence
        _set_time(msg.receive_realtime, realtime_ns)
        msg.receive_monotonic_ns = monotonic_ns
        for key, value in values.items():
            if key != 'source_time_ns':
                setattr(msg, key, value)
        self.rmc_pub.publish(msg)
        with self._lock:
            self._last_rmc_mono_ns = monotonic_ns

    def _publish_diagnostics(self):
        now_ns = time.monotonic_ns()
        with self._lock:
            values = {
                'nav_connected': str(self._nav_connected).lower(),
                'gpsd_connected': str(self._gpsd_connected).lower(),
                'nav_worker_alive': str(
                    self._workers[0].is_alive()).lower(),
                'rmc_worker_alive': str(
                    self._workers[1].is_alive()).lower(),
                'nav_frames': str(self._nav_sequence),
                'nav_raw_chunks': str(self._raw_sequence),
                'rmc_sentences': str(self._rmc_sequence),
                'nav_bytes': str(self._nav_bytes),
                'nav_discarded_bytes': str(self._nav_discarded),
                'nav_decode_errors': str(self._nav_errors),
                'rmc_parse_errors': str(self._rmc_errors),
                'nav_age_s': (
                    'inf' if not self._last_nav_mono_ns else '%.3f' % (
                        (now_ns - self._last_nav_mono_ns) / 1e9)),
                'rmc_age_s': (
                    'inf' if not self._last_rmc_mono_ns else '%.3f' % (
                        (now_ns - self._last_rmc_mono_ns) / 1e9)),
                'nav_crc_policy': (
                    'not_evaluated_by_operator_requirement'),
                'antenna_setup': 'dual_antenna',
            }
        healthy = (
            values['nav_connected'] == 'true'
            and values['gpsd_connected'] == 'true'
            and values['nav_worker_alive'] == 'true'
            and values['rmc_worker_alive'] == 'true'
            and values['nav_decode_errors'] == '0'
            and values['rmc_parse_errors'] == '0')
        status = DiagnosticStatus()
        status.name = 'autohar_gnss_receiver'
        status.hardware_id = self.nav_device + '+' + self.rmc_source
        status.level = (
            DiagnosticStatus.OK if healthy else DiagnosticStatus.ERROR)
        status.message = 'streaming' if healthy else 'GNSS stream not ready'
        status.values = [KeyValue(key=key, value=value)
                         for key, value in sorted(values.items())]
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        array.status = [status]
        self.diag_pub.publish(array)

    def destroy_node(self):
        self._stop.set()
        for worker in self._workers:
            worker.join(timeout=2.0)
        return super().destroy_node()


def main():
    rclpy.init()
    node = GnssReceiver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
