import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from hipnuc_hi14_driver.hi83_decoder import decode  # noqa: E402
from hipnuc_hi14_driver.hipnuc_frame import FrameParser, crc16_ccitt  # noqa: E402
from hipnuc_hi14_driver.time_sync import (  # noqa: E402
    DeviceTimeError,
    DeviceTimeMapper,
    StampDiag,
    StampPolicy,
    check_chrony_source,
    check_chrony_tracking,
    sample_host_clocks,
)


def make_hi83_payload(system_time_us):
    payload = bytearray(92)
    payload[0] = 0x83
    struct.pack_into("<I", payload, 4, 0x000000FF)
    struct.pack_into("<I", payload, 72, system_time_us)
    payload[80:87] = bytes((0, 1, 1, 0, 0, 0, 0))
    return bytes(payload)


def frame(payload):
    header = b"\x5a\xa5" + struct.pack("<H", len(payload))
    crc = crc16_ccitt(header)
    crc = crc16_ccitt(payload, crc)
    return header + struct.pack("<H", crc) + payload


def sample(value):
    return SimpleNamespace(system_time_us=value)


def test_crc_known_vectors_and_empty_input():
    assert crc16_ccitt(b"123456789") == 0x31C3
    assert crc16_ccitt(b"123456789", 0xFFFF) == 0x29B1
    assert crc16_ccitt(b"", 0x1234) == 0x1234


@pytest.mark.parametrize("seed", [0, 1, 0x1234, 0xFFFF])
def test_crc_matches_bitwise_reference_and_split_updates(seed):
    import random
    rng = random.Random(1117)
    for size in (0, 1, 4, 92, 255, 1024):
        data = bytes(rng.randrange(256) for _ in range(size))
        expected = seed
        for byte in data:
            expected ^= byte << 8
            for _ in range(8):
                expected = ((expected << 1) ^ (0x1021 if expected & 0x8000 else 0)) & 0xFFFF
        assert crc16_ccitt(data, seed) == expected
        split = size // 3
        assert crc16_ccitt(data[split:], crc16_ccitt(data[:split], seed)) == expected


def test_multi_frame_single_read_preserves_device_cadence():
    parser = FrameParser()
    wire = frame(make_hi83_payload(100_000)) + frame(make_hi83_payload(102_000))
    payloads = parser.feed(wire)
    samples = [decode(payload) for payload in payloads]
    policy = StampPolicy("system_time")
    result = policy.stamp_batch(samples, 1_800_000_000_000_000_000,
                                900_000_000_000_000_000)
    stamps = [value for value, source in result]
    assert len(stamps) == 2
    assert all(source == "system_time" for _, source in result)
    assert stamps[1] - stamps[0] == 2_000_000
    assert stamps[0] < stamps[1]


def test_arbitrary_serial_chunks_still_decode_and_stamp_strictly():
    parser = FrameParser()
    wire = b"".join(frame(make_hi83_payload(value))
                    for value in (10, 2010, 4010, 6010))
    payloads = []
    payloads.extend(parser.feed(wire[:7]))
    payloads.extend(parser.feed(wire[7:117]))
    payloads.extend(parser.feed(wire[117:]))
    samples = [decode(payload) for payload in payloads]
    result = StampPolicy("system_time").stamp_batch(
        samples, 2_000_000_000_000, 1_000_000_000_000)
    stamps = [value for value, _ in result]
    assert len(stamps) == 4
    assert [b - a for a, b in zip(stamps, stamps[1:])] == [2_000_000] * 3


def test_crc_bad_frame_is_discarded_and_following_good_frame_survives():
    parser = FrameParser()
    bad = bytearray(frame(make_hi83_payload(10)))
    bad[-1] ^= 0x01
    good_payload = make_hi83_payload(2010)

    payloads = parser.feed(bytes(bad) + frame(good_payload))

    assert payloads == [good_payload]
    assert parser.crc_errors == 1
    assert parser.frames_ok == 1


def test_uint32_wrap_is_unwrapped_once():
    mapper = DeviceTimeMapper()
    stamps = mapper.map_batch(
        [0xFFFFF830, 0x00000000, 0x000007D0], 5_000_000_000_000,
        4_000_000_000_000)
    assert [b - a for a, b in zip(stamps, stamps[1:])] == [2_000_000] * 2
    assert mapper.wraps == 1


@pytest.mark.parametrize(
    "bad_value,next_values,counter_name",
    ((3000, [5000, 7000], "duplicate_events"),
     (900, [2900, 4900], "reset_events")),
)
def test_duplicate_or_non_wrap_backward_drops_batch_and_recovers(
        bad_value, next_values, counter_name):
    mapper = DeviceTimeMapper()
    first = mapper.map_batch(
        [1000, 3000], 5_003_000_000, 4_003_000_000)
    with pytest.raises(DeviceTimeError):
        mapper.map_batch([bad_value], 5_005_000_000, 4_005_000_000)
    assert mapper.fatal_reason
    mapper.discard_fault_batch([bad_value])
    resumed = mapper.map_batch(
        next_values, 5_100_000_000, 4_100_000_000)

    assert resumed[0] > first[-1]
    assert resumed[1] - resumed[0] == 2_000_000
    assert mapper.fatal_reason is None
    assert mapper.fault_events == 1
    assert mapper.fault_batches == 1
    assert mapper.fault_samples == 1
    assert mapper.fault_reanchors == 1
    assert getattr(mapper, counter_name) == 1


def test_observed_device_reset_uses_new_epoch_and_preserves_stamp_floor():
    mapper = DeviceTimeMapper(max_gap_s=0.25, expected_period_us=2000)
    first = mapper.map_batch(
        [1_677_084_021, 1_677_086_021],
        5_002_000_000, 4_002_000_000)
    with pytest.raises(DeviceTimeError, match="reset/backward"):
        mapper.map_batch(
            [1_232_011], 5_004_000_000, 4_004_000_000)
    mapper.discard_fault_batch([1_232_011])
    resumed = mapper.map_batch(
        [1_234_011, 1_236_011],
        5_100_000_000, 4_100_000_000)

    assert resumed[0] > first[-1]
    assert resumed[1] - resumed[0] == 2_000_000
    assert mapper.reset_events == 1
    assert mapper.last_fault_reason == (
        "system_time_us reset/backward: previous=1677086021 "
        "current=1232011")


def test_implausible_device_gap_is_not_hidden():
    mapper = DeviceTimeMapper(max_gap_s=0.01)
    mapper.map_batch([100], 5_000_000_000, 4_000_000_000)
    with pytest.raises(DeviceTimeError, match="gap"):
        mapper.map_batch([20_100], 5_020_000_000, 4_020_000_000)


def test_pointlio_strict_gate_rejects_one_missing_500hz_sample():
    mapper = DeviceTimeMapper(max_gap_s=0.003, expected_period_us=2000)
    mapper.map_batch([100], 5_000_000_000, 4_000_000_000)
    with pytest.raises(DeviceTimeError, match="gap=4000 us"):
        mapper.map_batch([4100], 5_004_000_000, 4_004_000_000)


def test_missing_sample_delta_is_counted_without_changing_time():
    mapper = DeviceTimeMapper(expected_period_us=2000)
    stamps = mapper.map_batch(
        [100, 2100, 6100], 5_010_000_000, 4_010_000_000)
    assert stamps[2] - stamps[1] == 4_000_000
    assert mapper.gap_events == 1


def test_production_gap_gate_preserves_forward_gap_and_continues():
    mapper = DeviceTimeMapper(max_gap_s=0.25, expected_period_us=2000)
    first = mapper.map_batch(
        [100, 2100], 5_002_000_000, 4_002_000_000)
    second = mapper.map_batch(
        [20_095, 22_095], 5_022_000_000, 4_022_000_000)

    assert second[0] - first[-1] == 17_995_000
    assert second[1] - second[0] == 2_000_000
    assert mapper.gap_events == 1
    assert mapper.fatal_reason is None


@pytest.mark.parametrize("bad_batch", (
    [262_100, 264_100],
    [4_100, 264_100],
))
def test_observed_260ms_gap_drops_batch_reanchors_and_continues(bad_batch):
    mapper = DeviceTimeMapper(max_gap_s=0.25, expected_period_us=2000)
    first = mapper.map_batch(
        [100, 2100], 5_002_000_000, 4_002_000_000)
    with pytest.raises(DeviceTimeError, match="gap=260000 us"):
        mapper.map_batch(
            bad_batch, 5_264_000_000, 4_264_000_000)
    mapper.discard_forward_gap_batch(bad_batch)
    second = mapper.map_batch(
        [266_100, 268_100], 5_268_000_000, 4_268_000_000)

    assert second[0] - first[-1] == 264_000_000
    assert second[1] - second[0] == 2_000_000
    assert mapper.gap_events == 1
    assert mapper.discard_reanchors == 1
    assert mapper.fatal_reason is None


def test_gap_discard_records_and_recovers_a_following_device_reset():
    mapper = DeviceTimeMapper(max_gap_s=0.25)
    first = mapper.map_batch([100], 5_000_000_000, 4_000_000_000)
    with pytest.raises(DeviceTimeError, match="gap"):
        mapper.map_batch([300_100], 5_300_000_000, 4_300_000_000)
    mapper.discard_forward_gap_batch([300_100])
    with pytest.raises(DeviceTimeError, match="reset/backward"):
        mapper.map_batch([200], 5_302_000_000, 4_302_000_000)
    mapper.discard_fault_batch([200])
    resumed = mapper.map_batch(
        [2200, 4200], 5_400_000_000, 4_400_000_000)

    assert resumed[0] > first[-1]
    assert mapper.gap_reanchors == 1
    assert mapper.reset_events == 1
    assert mapper.fault_events == 2


def test_production_gap_gate_continues_after_multi_second_crc_burst():
    mapper = DeviceTimeMapper(max_gap_s=0.25, expected_period_us=2000)
    first = mapper.map_batch(
        [100, 2100], 5_002_000_000, 4_002_000_000)
    with pytest.raises(DeviceTimeError, match="gap"):
        mapper.map_batch(
            [5_000_095, 5_002_095],
            10_002_000_000, 9_002_000_000)
    mapper.discard_forward_gap_batch([5_000_095, 5_002_095])
    second = mapper.map_batch(
        [5_004_095, 5_006_095],
        10_006_000_000, 9_006_000_000)

    assert second[0] - first[-1] == 5_002_000_000
    assert second[1] - second[0] == 2_000_000
    assert mapper.gap_events == 1
    assert mapper.discard_reanchors == 1
    assert mapper.fatal_reason is None


def test_recovery_without_a_fault_reason_is_rejected():
    mapper = DeviceTimeMapper(max_gap_s=0.25)
    with pytest.raises(DeviceTimeError, match="requires a timestamp fault"):
        mapper.discard_fault_batch([2000])


def test_realtime_step_drops_batch_then_reanchors():
    mapper = DeviceTimeMapper(realtime_step_limit_ms=5.0)
    first = mapper.map_batch([100], 5_000_000_000, 4_000_000_000)
    with pytest.raises(DeviceTimeError, match="CLOCK_REALTIME step"):
        mapper.map_batch([2100], 5_010_000_000, 4_002_000_000)
    mapper.discard_fault_batch([2100])
    resumed = mapper.map_batch(
        [4100], 5_020_000_000, 4_012_000_000)
    assert resumed[0] > first[-1]
    assert mapper.fault_events == 1


def test_too_early_reanchor_batch_is_dropped_until_strictly_increasing():
    mapper = DeviceTimeMapper()
    first = mapper.map_batch([1000], 5_000_000_000, 4_000_000_000)
    with pytest.raises(DeviceTimeError, match="reset/backward"):
        mapper.map_batch([100], 5_001_000_000, 4_001_000_000)
    mapper.discard_fault_batch([100])
    with pytest.raises(DeviceTimeError, match="not strictly increasing"):
        mapper.map_batch(
            [2100, 4100], 5_001_000_000, 4_001_000_000)
    mapper.discard_fault_batch([2100, 4100])
    resumed = mapper.map_batch(
        [6100, 8100], 5_100_000_000, 4_100_000_000)

    assert resumed[0] > first[-1]
    assert mapper.fault_events == 2
    assert mapper.reset_events == 1
    assert mapper.fault_reanchors == 2


def test_external_host_clock_sample_fault_arms_reanchor_without_samples():
    mapper = DeviceTimeMapper()
    first = mapper.map_batch([1000], 5_000_000_000, 4_000_000_000)
    mapper.discard_fault_batch(
        [], reason="CLOCK_MONOTONIC moved backward while sampling")
    resumed = mapper.map_batch(
        [3000], 5_010_000_000, 4_010_000_000)

    assert resumed[0] > first[-1]
    assert mapper.fault_samples == 0
    assert mapper.fault_events == 1


def test_continuous_realtime_slew_rejects_future_batch_then_recovers():
    mapper = DeviceTimeMapper(future_stamp_limit_ms=50.0)
    realtime_origin = 5_000_000_000_000
    monotonic_origin = 4_000_000_000_000
    mapper.map_batch([1000], realtime_origin, monotonic_origin)
    with pytest.raises(DeviceTimeError, match="in the future"):
        for batch in range(1, 80):
            mapper.map_batch(
                [1000 + batch * 20_000],
                realtime_origin + batch * 19_000_000,
                monotonic_origin + batch * 20_000_000)
    floor = mapper.last_good_stamp_ns
    last_raw = 1000 + batch * 20_000
    mapper.discard_fault_batch([last_raw])
    resumed = mapper.map_batch(
        [last_raw + 2000], realtime_origin + 2_000_000_000,
        monotonic_origin + 2_000_000_000)
    assert resumed[0] > floor
    assert mapper.fatal_reason is None


def test_sustained_rate_rejections_reject_batch_then_recover():
    mapper = DeviceTimeMapper(
        future_stamp_limit_ms=500.0, rate_rejection_limit=3)
    realtime_origin = 5_000_000_000_000
    monotonic_origin = 4_000_000_000_000
    with pytest.raises(DeviceTimeError, match="rejected 3 consecutive"):
        for batch in range(600):
            elapsed_ns = batch * 20_200_000
            mapper.map_batch(
                [1000 + batch * 20_000],
                realtime_origin + elapsed_ns,
                monotonic_origin + elapsed_ns)
    floor = mapper.last_good_stamp_ns
    last_raw = 1000 + batch * 20_000
    mapper.discard_fault_batch([last_raw])
    resumed = mapper.map_batch(
        [last_raw + 2000], realtime_origin + 20_000_000_000,
        monotonic_origin + 20_000_000_000)
    assert resumed[0] > floor
    assert mapper.fatal_reason is None


def test_chrony_startup_gate_accepts_settled_clock_and_rejects_slew():
    settled = """System time     : 0.000051000 seconds slow of NTP time
Last offset     : -0.000941000 seconds
"""
    assert check_chrony_tracking(settled) == pytest.approx((-0.051, -0.941))
    slewing = """System time     : 2.750345230 seconds fast of NTP time
Last offset     : -0.003671689 seconds
"""
    with pytest.raises(DeviceTimeError, match="Chrony not converged"):
        check_chrony_tracking(slewing)


def test_chrony_startup_gate_rejects_missing_fields():
    with pytest.raises(DeviceTimeError, match="missing Last offset"):
        check_chrony_tracking("System time : 0.000001 seconds fast")


def test_chrony_source_gate_accepts_selected_fresh_nmea():
    sources = "#* NMEA 0 4 377 15 +20us[-921us] +/- 200ms\n"
    assert check_chrony_source(sources) == ("#*", 0o377, 15.0)


@pytest.mark.parametrize("line", (
    "#? NMEA 0 4 0 50m +20us[-921us] +/- 200ms",
    "#* NMEA 0 4 377 61 +20us[-921us] +/- 200ms",
))
def test_chrony_source_gate_rejects_offline_or_stale_nmea(line):
    with pytest.raises(DeviceTimeError, match="source NMEA not ready"):
        check_chrony_source(line)


def test_sandwich_clock_sample_rejects_preempted_pair():
    values = iter((
        1_000_000_000, 5_000_000_000, 1_013_000_000,
        2_000_000_000, 6_000_000_000, 2_000_020_000,
        3_000_000_000, 7_000_000_000, 3_000_040_000,
    ))

    def fake_clock(_clock_id):
        return next(values)

    realtime_ns, monotonic_ns, span_ns = sample_host_clocks(
        attempts=3, clock_gettime_ns=fake_clock)
    assert realtime_ns == 6_000_000_000
    assert monotonic_ns == 2_000_010_000
    assert span_ns == 20_000


def test_wide_host_clock_sample_is_fail_closed():
    mapper = DeviceTimeMapper(host_clock_sample_max_span_ms=1.0)
    with pytest.raises(DeviceTimeError, match="host clock sample span"):
        mapper.map_batch([100], 5_000_000_000, 4_000_000_000,
                         host_clock_sample_span_ns=1_000_001)


def test_online_rate_tracking_stops_device_clock_drift_without_stamp_jump():
    mapper = DeviceTimeMapper()
    realtime_origin = 1_800_000_000_000_000_000
    monotonic_origin = 900_000_000_000_000_000
    first_device_us = 19_000
    all_stamps = []
    final_residuals = []

    for batch in range(1500):
        raw_times = [batch * 20_000 + 1000 + index * 2000
                     for index in range(10)]
        device_elapsed_us = raw_times[-1] - first_device_us
        host_elapsed_ns = int(round(device_elapsed_us * 999.8))
        transport_jitter_ns = (batch % 7) * 50_000
        arrival_monotonic_ns = (monotonic_origin + host_elapsed_ns +
                                transport_jitter_ns)
        arrival_realtime_ns = (realtime_origin + host_elapsed_ns +
                               transport_jitter_ns)
        stamps = mapper.map_batch(
            raw_times, arrival_realtime_ns, arrival_monotonic_ns,
            host_clock_sample_span_ns=10_000)
        all_stamps.extend(stamps)
        if batch >= 1400:
            final_residuals.append(arrival_realtime_ns - stamps[-1])

    assert all(b > a for a, b in zip(all_stamps, all_stamps[1:]))
    assert mapper.rate_updates > 0
    applied_ppm = (mapper.scale_ns_per_us / 1000.0 - 1.0) * 1_000_000.0
    assert applied_ppm == pytest.approx(-200.0, abs=20.0)
    assert max(final_residuals) - min(final_residuals) < 1_000_000


def test_legacy_utc_policy_remains_explicitly_available():
    utc_sample = SimpleNamespace(
        utc_synced=True,
        utc=(2026, 8, 17, 1, 2, 3, 4),
        utc_valid=lambda: True,
    )
    result = StampPolicy("utc").stamp_batch(
        [utc_sample], 9_000_000_000, 8_000_000_000)
    assert result[0][1] == "utc"


def test_system_time_single_sample_api_is_rejected():
    with pytest.raises(ValueError, match="stamp_batch"):
        StampPolicy("system_time").stamp(sample(1), 2)


def test_stamp_diag_report_cannot_reset_during_add():
    entered = threading.Event()
    release = threading.Event()

    class BlockingList(list):
        def append(self, value):
            entered.set()
            assert release.wait(1.0)
            super().append(value)

    diag = StampDiag()
    diag._t = BlockingList()
    add_thread = threading.Thread(
        target=diag.add,
        args=(2_000_000, 1_000_000, "system_time", False))
    add_thread.start()
    assert entered.wait(1.0)

    report_done = threading.Event()

    def report():
        diag.report(1, 0, 0)
        report_done.set()

    report_thread = threading.Thread(target=report)
    report_thread.start()
    time.sleep(0.02)
    assert not report_done.is_set()
    release.set()
    add_thread.join(1.0)
    report_thread.join(1.0)
    assert report_done.is_set()
