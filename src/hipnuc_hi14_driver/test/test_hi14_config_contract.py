from pathlib import Path
import sys
import threading

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

def test_default_config_is_no_pps_relative_time_baseline():
    data = yaml.safe_load(
        (PACKAGE_ROOT / "config" / "hi14_params.yaml").read_text(encoding="utf-8"))
    params = data["hi14_imu_driver"]["ros__parameters"]
    assert params["port"] == "/dev/imu_hi14"
    assert params["imu_topic"] == "/imu/data"
    assert params["imu_qos_depth"] == 256
    assert params["stamp_source"] == "system_time"
    assert params["relative_time_calibrated"] is True
    assert params["device_time_max_gap_s"] == 0.25
    assert params["realtime_step_limit_ms"] > 0
    assert params["host_clock_sample_max_span_ms"] > 0
    assert params["future_stamp_limit_ms"] == 50.0
    assert params["rate_rejection_limit"] == 3
    assert params["require_chrony_ready"] is True
    assert params["chrony_system_time_limit_ms"] == 10.0
    assert params["chrony_last_offset_limit_ms"] == 10.0
    assert params["chrony_source_name"] == "NMEA"
    assert params["chrony_source_max_last_rx_s"] == 60.0
    assert params["expected_period_us"] == 2000
    assert params["serial_stale_timeout_s"] == 0.25
    assert params["serial_reopen_delay_s"] == 0.0


def test_driver_uses_explicit_host_clocks_and_rejects_sim_time():
    source = (PACKAGE_ROOT / "hipnuc_hi14_driver" / "driver_node.py").read_text(
        encoding="utf-8")
    assert "sample_host_clocks()" in source
    assert "rejects use_sim_time=true" in source
    assert 'p("stamp_source", "system_time")' in source
    assert 'p("imu_qos_depth", 256)' in source
    assert "depth=self.imu_qos_depth" in source
    assert "time_fault_dropped" in source
    assert 'key="crc_discard_policy", value="drop_bad_frame_continue"' in source
    assert 'value="record_forward_gap_continue"' in source
    assert 'key="device_time_gap_events"' in source
    assert 'key="crc_gap_reanchors"' in source
    assert 'key="device_time_gap_dropped"' in source
    assert 'key="device_time_gap_reanchors"' in source
    assert 'key="time_fault_policy"' in source
    assert 'key="time_fault_events"' in source
    assert 'key="time_fault_batches"' in source
    assert 'key="time_fault_reanchors"' in source
    assert 'key="time_fault_reanchors_armed"' in source
    assert 'key="last_time_fault"' in source
    assert 'key="device_time_reset_events"' in source
    assert 'key="device_time_duplicate_events"' in source
    assert 'key="host_clock_sample_faults"' in source
    assert "and crc_discarded" not in source
    assert "check_chrony_tracking" in source
    assert '["chronyc", "tracking"]' in source
    assert '["chronyc", "sources", "-n"]' in source
    assert "HI14 serial worker failed" in source
    assert "serial byte stream stale" in source
    assert "class _SerialStaleError(RuntimeError):" in source
    assert "except _SerialStaleError as e:" in source
    assert "closing and reopening serial while the HI14 node" in source
    assert 'key="serial_stale_policy"' in source
    assert 'key="serial_stale_events"' in source
    assert 'key="last_serial_stale_age_s"' in source
    assert "_last_serial_data_monotonic_ns" in source
    assert 'key="serial_stale_basis", value="raw_serial_bytes"' in source
    assert "rclpy.shutdown()" in source
    assert "from rclpy.executors import ExternalShutdownException" in source
    assert "except (KeyboardInterrupt, ExternalShutdownException):" in source
    serial_loop_impl = source[
        source.index("    def _serial_loop_impl(self):"):
        source.index("    def _raise_if_serial_stale", source.index(
            "    def _serial_loop_impl(self):"))
    ]
    assert "except _SerialStaleError as e:" in serial_loop_impl
    assert "except DeviceTimeError as exc:" in serial_loop_impl
    assert "rclpy.shutdown()" not in serial_loop_impl


def test_serial_stale_closes_and_reopens_without_stopping_worker(monkeypatch):
    from hipnuc_hi14_driver import driver_node

    class FakeLogger:
        def info(self, *args, **kwargs):
            pass

        def warn(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    class FakeSerial:
        def __init__(self):
            self.closed = False

        def read(self, _size):
            return b""

        def close(self):
            self.closed = True

    node = object.__new__(driver_node.Hi14DriverNode)
    node._stop = threading.Event()
    node.port = "/dev/fake_hi14"
    node.baud = 921600
    node.reconnect_period = 0.01
    node.serial_stale_timeout_s = 0.25
    node.serial_reopen_delay_s = 0.
    node._serial_stale_active = False
    node._serial_stale_events = 0
    node._serial_stale_reopens = 0
    node._last_serial_stale_age_s = 0.0
    node.get_logger = lambda: FakeLogger()

    handles = []
    stop_before_second_open = []

    def open_serial(*args, **kwargs):
        del args, kwargs
        if handles:
            stop_before_second_open.append(node._stop.is_set())
            node._stop.set()
        handle = FakeSerial()
        handles.append(handle)
        return handle

    clock = iter((0, 0, 300_000_001, 600_000_000, 600_000_000))
    monkeypatch.setattr(driver_node.serial, "Serial", open_serial)
    monkeypatch.setattr(driver_node.rclpy, "ok", lambda: True)
    monkeypatch.setattr(driver_node.time, "monotonic_ns", lambda: next(clock))

    node._serial_loop_impl()

    assert len(handles) == 2
    assert handles[0].closed is True
    assert handles[1].closed is True
    assert stop_before_second_open == [False]
    assert node._serial_stale_events == node._serial_stale_reopens == 1
    assert node._last_serial_stale_age_s > node.serial_stale_timeout_s


def test_delayed_reopen_reports_short_gap_and_reuses_port_but_reopens_on_sustained_gap(monkeypatch):
    from types import SimpleNamespace
    from hipnuc_hi14_driver import driver_node

    node = object.__new__(driver_node.Hi14DriverNode)
    node.port, node.baud, node._stop = '/dev/fake_hi14', 921600, threading.Event()
    node.serial_stale_timeout_s, node.serial_reopen_delay_s = .25, 1.75
    node._serial_stale_events = node._serial_stale_reopens = 0
    node._serial_stale_active = False
    log = []
    node.get_logger = lambda: SimpleNamespace(info=log.append, error=log.append)
    node.parser = SimpleNamespace(feed=lambda data: [])
    batches, handles, checkpoints = [], [], []
    node._handle_payload_batch = lambda *args: batches.append(now[0])
    now = [0]
    script = iter([(300_000_000, b''), (450_000_000, b'resumed'),
                   (800_000_000, b''), (2_400_000_000, b''), (2_500_000_000, b'')])

    def read(_size):
        checkpoints.append((node._serial_stale_active, len(batches), len(handles)))
        now[0], data = next(script)
        return data

    def open_port(*args, **kwargs):
        handle = SimpleNamespace(read=read, closed=False)
        handle.close = lambda: setattr(handle, 'closed', True)
        if handles:
            node._stop.set()
        handles.append(handle)
        return handle

    monkeypatch.setattr(driver_node.rclpy, 'ok', lambda: True)
    monkeypatch.setattr(driver_node.serial, 'Serial', open_port)
    monkeypatch.setattr(driver_node.time, 'monotonic_ns', lambda: now[0])
    monkeypatch.setattr(driver_node, 'sample_host_clocks', lambda: (now[0], now[0], 0))
    node._serial_loop_impl()
    assert checkpoints == [(False, 0, 1), (True, 0, 1), (False, 1, 1), (True, 1, 1), (True, 1, 1)]
    assert batches == [450_000_000] and node._serial_stale_events == 2
    assert len(handles) == 2 and all(h.closed for h in handles) and node._serial_stale_reopens == 1


def test_host_clock_sample_fault_does_not_stop_worker_or_shutdown(monkeypatch):
    from hipnuc_hi14_driver import driver_node

    class FakeLogger:
        def info(self, *args, **kwargs):
            pass

        def warn(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    class FakeParser:
        def feed(self, _data):
            return []

    class FakeSerial:
        def __init__(self):
            self.closed = False
            self.reads = 0
            self.stop_before_second_read = None

        def read(self, _size):
            self.reads += 1
            if self.reads == 1:
                return b"clock-fault-batch"
            self.stop_before_second_read = node._stop.is_set()
            node._stop.set()
            return b""

        def close(self):
            self.closed = True

    node = object.__new__(driver_node.Hi14DriverNode)
    node._stop = threading.Event()
    node.port = "/dev/fake_hi14"
    node.baud = 921600
    node.reconnect_period = 0.01
    node.parser = FakeParser()
    node._serial_stale_active = False
    node.get_logger = lambda: FakeLogger()
    node._last_serial_data_monotonic_ns = 0
    node._host_clock_sample_faults = 0
    node._decode_payloads = lambda _payloads: []
    node._raise_if_serial_stale = lambda _now: None
    recovered = []
    node._recover_runtime_time_fault = (
        lambda samples, exc: recovered.append((samples, str(exc))))

    handle = FakeSerial()
    shutdown_calls = []
    monkeypatch.setattr(driver_node.serial, "Serial", lambda *a, **k: handle)
    monkeypatch.setattr(driver_node.rclpy, "ok", lambda: True)
    monkeypatch.setattr(
        driver_node, "sample_host_clocks",
        lambda: (_ for _ in ()).throw(
            driver_node.DeviceTimeError(
                "CLOCK_MONOTONIC moved backward while sampling")))
    monkeypatch.setattr(
        driver_node.rclpy, "shutdown", lambda: shutdown_calls.append(True))

    node._serial_loop_impl()

    assert handle.reads == 2
    assert handle.stop_before_second_read is False
    assert handle.closed is True
    assert node._host_clock_sample_faults == 1
    assert recovered == [
        ([], "CLOCK_MONOTONIC moved backward while sampling")]
    assert shutdown_calls == []


def test_reset_batch_is_dropped_and_following_batch_is_published():
    from types import SimpleNamespace

    from hipnuc_hi14_driver import driver_node
    from hipnuc_hi14_driver.time_sync import StampPolicy

    class FakeLogger:
        def error(self, *args, **kwargs):
            pass

    node = object.__new__(driver_node.Hi14DriverNode)
    node._stop = threading.Event()
    node.stamp_source = "system_time"
    node.policy = StampPolicy(
        "system_time", device_time_max_gap_s=0.25,
        expected_period_us=2000)
    node.parser = SimpleNamespace(crc_errors=0)
    node._decode_payloads = lambda payloads: payloads
    node._last_valid_frame_monotonic_ns = 0
    node._crc_errors_at_last_valid_frame = 0
    node._time_fault = None
    node._last_time_fault = None
    node._time_fault_dropped = 0
    node._device_time_gap_dropped = 0
    node._crc_gap_reanchors = 0
    node.get_logger = lambda: FakeLogger()
    published = []
    node._publish_sample = (
        lambda sample, stamp, source, arrival: published.append(
            (sample.system_time_us, stamp, source, arrival)))

    node._handle_payload_batch(
        [SimpleNamespace(system_time_us=1_677_084_021),
         SimpleNamespace(system_time_us=1_677_086_021)],
        5_002_000_000, 4_002_000_000, 0)
    floor = published[-1][1]
    node._handle_payload_batch(
        [SimpleNamespace(system_time_us=1_232_011)],
        5_004_000_000, 4_004_000_000, 0)
    node._handle_payload_batch(
        [SimpleNamespace(system_time_us=1_234_011),
         SimpleNamespace(system_time_us=1_236_011)],
        5_100_000_000, 4_100_000_000, 0)

    assert [value[0] for value in published] == [
        1_677_084_021, 1_677_086_021, 1_234_011, 1_236_011]
    assert published[2][1] > floor
    assert published[3][1] - published[2][1] == 2_000_000
    assert node._stop.is_set() is False
    assert node._time_fault is None
    assert node._time_fault_dropped == 1
    assert node.policy.device_mapper.reset_events == 1
