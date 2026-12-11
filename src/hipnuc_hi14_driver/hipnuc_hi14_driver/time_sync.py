# -*- coding: utf-8 -*-
"""HI14 timestamp policies and diagnostics.

The installed IMU has no PPS input.  The production baseline maps the HI83
``system_time_us`` counter onto Jetson ``CLOCK_REALTIME``.  Device time provides
the per-sample cadence; serial read completion is only the initial host anchor
and a continuing diagnostic observation.  This is software relative-time
reconstruction, not proof of PPS-grade or sub-millisecond absolute UTC time.
"""
import calendar
from collections import deque
import math
import statistics
import threading
import time


UINT32_MOD = 1 << 32
WRAP_HIGH = 0xF0000000
WRAP_LOW = 0x0FFFFFFF
RATE_WINDOW_NS = 60_000_000_000
RATE_MIN_SPAN_NS = 10_000_000_000
RATE_UPDATE_BATCHES = 16
RATE_LIMIT_PPM = 2000.0
RATE_SMOOTHING = 0.25
CLOCK_REALTIME = getattr(time, "CLOCK_REALTIME", 0)
CLOCK_MONOTONIC = getattr(time, "CLOCK_MONOTONIC", 1)


def sample_host_clocks(attempts: int = 3, clock_gettime_ns=None):
    """Return a tightly bracketed ``(realtime, monotonic, span)`` sample.

    Reading the two clocks once each can mistake a scheduler preemption between
    the reads for a wall-clock step.  Bracket REALTIME with MONOTONIC, retry a
    few times, and use the narrowest midpoint observation.
    """
    if attempts <= 0:
        raise ValueError("attempts must be > 0")
    read_clock = clock_gettime_ns or time.clock_gettime_ns
    best = None
    for _ in range(attempts):
        before_ns = int(read_clock(CLOCK_MONOTONIC))
        realtime_ns = int(read_clock(CLOCK_REALTIME))
        after_ns = int(read_clock(CLOCK_MONOTONIC))
        if after_ns < before_ns:
            continue
        span_ns = after_ns - before_ns
        candidate = (span_ns, realtime_ns, (before_ns + after_ns) // 2)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise DeviceTimeError("CLOCK_MONOTONIC moved backward while sampling")
    return best[1], best[2], best[0]


class DeviceTimeError(RuntimeError):
    """A timestamp contract violation; the current batch is rejected."""


def check_chrony_tracking(text: str, system_time_limit_ms: float = 10.0,
                          last_offset_limit_ms: float = 10.0):
    """Parse ``chronyc tracking`` and fail unless both offsets are settled."""
    if system_time_limit_ms <= 0.0 or last_offset_limit_ms <= 0.0:
        raise ValueError("Chrony limits must be > 0")
    values = {}
    for line in text.splitlines():
        label, separator, remainder = line.partition(":")
        if not separator:
            continue
        label = label.strip()
        if label in ("System time", "Last offset"):
            try:
                fields = remainder.strip().split()
                value_ms = float(fields[0]) * 1000.0
                if label == "System time" and "slow" in fields:
                    value_ms = -abs(value_ms)
                elif label == "System time" and "fast" in fields:
                    value_ms = abs(value_ms)
                values[label] = value_ms
            except (IndexError, ValueError) as exc:
                raise DeviceTimeError(
                    "cannot parse Chrony %s" % label) from exc
    missing = [label for label in ("System time", "Last offset")
               if label not in values]
    if missing:
        raise DeviceTimeError(
            "chronyc tracking missing %s" % ", ".join(missing))
    system_time_ms = values["System time"]
    last_offset_ms = values["Last offset"]
    if (abs(system_time_ms) > system_time_limit_ms or
            abs(last_offset_ms) > last_offset_limit_ms):
        raise DeviceTimeError(
            "Chrony not converged: system_time=%+.3f ms (limit %.3f), "
            "last_offset=%+.3f ms (limit %.3f)"
            % (system_time_ms, system_time_limit_ms,
               last_offset_ms, last_offset_limit_ms))
    return system_time_ms, last_offset_ms


def check_chrony_source(text: str, source_name: str = "NMEA",
                        max_last_rx_s: float = 60.0):
    """Require the configured Chrony source to be selected and fresh."""
    if not source_name:
        raise ValueError("source_name must not be empty")
    if max_last_rx_s <= 0.0:
        raise ValueError("max_last_rx_s must be > 0")
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] != source_name:
            continue
        state = fields[0]
        try:
            reach = int(fields[4], 8)
            age_field = fields[5]
            unit = age_field[-1] if age_field[-1].isalpha() else ""
            multipliers = {"": 1.0, "s": 1.0, "m": 60.0,
                           "h": 3600.0, "d": 86400.0}
            if unit not in multipliers:
                raise ValueError("unsupported age unit")
            age_s = float(age_field[:-1] if unit else age_field)
            age_s *= multipliers[unit]
        except (IndexError, ValueError) as exc:
            raise DeviceTimeError(
                "cannot parse Chrony source %s status" % source_name) from exc
        if state != "#*" or reach == 0 or age_s > max_last_rx_s:
            raise DeviceTimeError(
                "Chrony source %s not ready: state=%s reach=%s "
                "last_rx_s=%.1f limit=%.1f"
                % (source_name, state, fields[4], age_s, max_last_rx_s))
        return state, reach, age_s
    raise DeviceTimeError(
        "chronyc sources missing configured source %s" % source_name)


class DeviceTimeMapper:
    """Unwrap u32 device microseconds and map them to ``CLOCK_REALTIME``.

    The newest sample in the first decoded serial batch is anchored to the
    read-completion realtime.  Every sample is then stamped from device-time
    deltas.  Duplicates, non-wrap reversals, implausible gaps, realtime steps,
    and non-increasing output reject the whole batch instead of being hidden by
    a ``last + 1 ns`` clamp.  The caller records the fault, discards that batch,
    and explicitly arms the next serial batch for a fresh host-time anchor.
    """

    def __init__(self, max_gap_s: float = 1.0, realtime_step_limit_ms: float = 5.0,
                 expected_period_us: int = 2000,
                 host_clock_sample_max_span_ms: float = 1.0,
                 future_stamp_limit_ms: float = 50.0,
                 rate_rejection_limit: int = 3):
        if max_gap_s <= 0.0:
            raise ValueError("max_gap_s must be > 0")
        if realtime_step_limit_ms <= 0.0:
            raise ValueError("realtime_step_limit_ms must be > 0")
        if expected_period_us <= 0:
            raise ValueError("expected_period_us must be > 0")
        if host_clock_sample_max_span_ms <= 0.0:
            raise ValueError("host_clock_sample_max_span_ms must be > 0")
        if future_stamp_limit_ms <= 0.0:
            raise ValueError("future_stamp_limit_ms must be > 0")
        if rate_rejection_limit <= 0:
            raise ValueError("rate_rejection_limit must be > 0")
        self.max_gap_us = int(max_gap_s * 1_000_000)
        self.realtime_step_limit_ns = int(realtime_step_limit_ms * 1_000_000)
        self.host_clock_sample_max_span_ns = int(
            host_clock_sample_max_span_ms * 1_000_000)
        self.future_stamp_limit_ns = int(future_stamp_limit_ms * 1_000_000)
        self.rate_rejection_limit = int(rate_rejection_limit)
        self.expected_period_us = int(expected_period_us)
        self.last_raw_us = None
        self.last_unwrapped_us = None
        self.last_stamp_ns = None
        self.last_good_stamp_ns = None
        self._recovery_floor_raw_us = None
        self._recovery_floor_stamp_ns = None
        self.last_host_clock_offset_ns = None
        self.host_clock_sample_span_ns_max = 0
        self.anchor_device_us = None
        self.anchor_stamp_ns = None
        self.scale_ns_per_us = 1000.0
        self.rate_estimate_ppm = 0.0
        self.rate_updates = 0
        self.rate_rejections = 0
        self.consecutive_rate_rejections = 0
        self.rate_observation_span_s = 0.0
        self._rate_observations = deque()
        self.fatal_reason = None
        self.wraps = 0
        self.gap_events = 0
        self.discard_reanchors = 0
        self.fault_events = 0
        self.fault_batches = 0
        self.fault_samples = 0
        self.fault_reanchors = 0
        self.completed_reanchors = 0
        self._reanchor_pending = False
        self.reset_events = 0
        self.duplicate_events = 0
        self.gap_reanchors = 0
        self.last_fault_reason = None
        self.batches = 0
        self.samples = 0
        self.batch_size_max = 0
        self.batch_span_us_max = 0
        self.period_us = []
        self.arrival_residual_ms = []

    def _fatal(self, reason: str):
        self.fatal_reason = reason
        raise DeviceTimeError(reason)

    def map_batch(self, raw_times_us, arrival_realtime_ns: int,
                  arrival_monotonic_ns: int,
                  host_clock_sample_span_ns: int = 0):
        if self.fatal_reason is not None:
            raise DeviceTimeError(self.fatal_reason)
        if not raw_times_us:
            return []
        if arrival_realtime_ns <= 0 or arrival_monotonic_ns <= 0:
            self._fatal("invalid host clock sample")
        if (host_clock_sample_span_ns < 0 or
                host_clock_sample_span_ns > self.host_clock_sample_max_span_ns):
            self._fatal(
                "host clock sample span=%d ns exceeds %d ns"
                % (host_clock_sample_span_ns,
                   self.host_clock_sample_max_span_ns))

        host_clock_offset_ns = arrival_realtime_ns - arrival_monotonic_ns
        if self.last_host_clock_offset_ns is not None:
            offset_delta_ns = host_clock_offset_ns - self.last_host_clock_offset_ns
            if abs(offset_delta_ns) > self.realtime_step_limit_ns:
                self._fatal(
                    "CLOCK_REALTIME step detected: realtime-monotonic delta=%d ns"
                    % offset_delta_ns)

        # Local state makes the whole batch transactional.
        prev_raw = self.last_raw_us
        prev_unwrapped = self.last_unwrapped_us
        if prev_raw is None and self._recovery_floor_raw_us is not None:
            prev_raw = self._recovery_floor_raw_us
            prev_unwrapped = 0
        unwrapped = []
        periods = []
        wraps = 0
        gap_events = 0
        for value in raw_times_us:
            raw = int(value)
            if raw < 0 or raw >= UINT32_MOD:
                self._fatal("system_time_us outside uint32: %r" % value)
            if prev_raw is None:
                current = raw
            else:
                if raw == prev_raw:
                    self._fatal("duplicate system_time_us=%d" % raw)
                if raw > prev_raw:
                    delta = raw - prev_raw
                elif prev_raw >= WRAP_HIGH and raw <= WRAP_LOW:
                    delta = UINT32_MOD - prev_raw + raw
                    wraps += 1
                else:
                    self._fatal(
                        "system_time_us reset/backward: previous=%d current=%d"
                        % (prev_raw, raw))
                if delta <= 0 or delta > self.max_gap_us:
                    self._fatal(
                        "system_time_us gap=%d us outside (0,%d]"
                        % (delta, self.max_gap_us))
                if delta > self.expected_period_us * 1.5:
                    gap_events += 1
                current = prev_unwrapped + delta
                periods.append(delta)
            unwrapped.append(current)
            prev_raw = raw
            prev_unwrapped = current

        anchor_device_us = (unwrapped[-1] if self.anchor_device_us is None
                            else self.anchor_device_us)
        anchor_stamp_ns = (arrival_realtime_ns if self.anchor_stamp_ns is None
                           else self.anchor_stamp_ns)
        stamps = [anchor_stamp_ns + int(round(
                            (value - anchor_device_us) * self.scale_ns_per_us))
                  for value in unwrapped]
        previous_stamp = self.last_stamp_ns
        if (previous_stamp is None
                and self._recovery_floor_stamp_ns is not None):
            previous_stamp = self._recovery_floor_stamp_ns
        for stamp in stamps:
            if previous_stamp is not None and stamp <= previous_stamp:
                self._fatal(
                    "mapped timestamp is not strictly increasing: previous=%d current=%d"
                    % (previous_stamp, stamp))
            previous_stamp = stamp
        future_ns = stamps[-1] - arrival_realtime_ns
        if future_ns > self.future_stamp_limit_ns:
            self._fatal(
                "mapped timestamp is %d ns in the future; limit=%d ns"
                % (future_ns, self.future_stamp_limit_ns))

        self.last_raw_us = prev_raw
        self.last_unwrapped_us = prev_unwrapped
        self.last_stamp_ns = stamps[-1]
        self._recovery_floor_raw_us = None
        self._recovery_floor_stamp_ns = None
        self.last_host_clock_offset_ns = host_clock_offset_ns
        self.host_clock_sample_span_ns_max = max(
            self.host_clock_sample_span_ns_max,
            host_clock_sample_span_ns)
        self.anchor_device_us = anchor_device_us
        self.anchor_stamp_ns = anchor_stamp_ns
        self.wraps += wraps
        self.gap_events += gap_events
        self.batches += 1
        self.samples += len(stamps)
        self.batch_size_max = max(self.batch_size_max, len(stamps))
        self.batch_span_us_max = max(
            self.batch_span_us_max, unwrapped[-1] - unwrapped[0])
        self.period_us.extend(periods)
        self.period_us = self.period_us[-4096:]
        self.arrival_residual_ms.append(
            (arrival_realtime_ns - stamps[-1]) * 1e-6)
        self.arrival_residual_ms = self.arrival_residual_ms[-1024:]
        self._update_rate(unwrapped[-1], arrival_monotonic_ns, stamps[-1])
        # ``_update_rate`` can itself reject the batch.  Only remember the
        # floor after every batch check has succeeded and the stamps are about
        # to be returned to the publisher.
        self.last_good_stamp_ns = stamps[-1]
        if self._reanchor_pending:
            self.completed_reanchors += 1
            self._reanchor_pending = False
        return stamps

    def discard_fault_batch(self, raw_times_us, reason=None):
        """Record a rejected batch and arm a clean next-batch re-anchor.

        The last successfully returned stamp remains the strict output floor.
        Device raw time is deliberately *not* retained as a floor because a
        duplicate/backward fault can indicate a new device epoch.  Every fault
        remains visible in cumulative diagnostics even after publication
        recovers.
        """
        fault_reason = str(reason or self.fatal_reason or '')
        if not fault_reason:
            raise DeviceTimeError(
                'discard recovery requires a timestamp fault reason')
        sample_count = len(raw_times_us)
        recovery_floor_stamp_ns = (
            self.last_good_stamp_ns
            if self.last_good_stamp_ns is not None
            else self._recovery_floor_stamp_ns)

        self.fault_events += 1
        self.fault_batches += 1
        self.fault_samples += sample_count
        self.fault_reanchors += 1
        self._reanchor_pending = True
        self.discard_reanchors += 1
        self.last_fault_reason = fault_reason
        new_device_epoch = False
        if fault_reason.startswith('system_time_us reset/backward:'):
            self.reset_events += 1
            new_device_epoch = True
        elif fault_reason.startswith('duplicate system_time_us='):
            self.duplicate_events += 1
            new_device_epoch = True
        if fault_reason.startswith('system_time_us gap='):
            self.gap_events += 1
            self.gap_reanchors += 1

        recovery_floor_raw_us = None
        if raw_times_us and not new_device_epoch:
            recovery_floor_raw_us = int(raw_times_us[-1])
            if (recovery_floor_raw_us < 0 or
                    recovery_floor_raw_us >= UINT32_MOD):
                raise DeviceTimeError(
                    'discard recovery counter outside uint32')

        self.last_raw_us = None
        self.last_unwrapped_us = None
        self.last_stamp_ns = None
        self._recovery_floor_raw_us = recovery_floor_raw_us
        self._recovery_floor_stamp_ns = recovery_floor_stamp_ns
        self.last_host_clock_offset_ns = None
        self.anchor_device_us = None
        self.anchor_stamp_ns = None
        self.scale_ns_per_us = 1000.0
        self.rate_estimate_ppm = 0.0
        self.consecutive_rate_rejections = 0
        self.rate_observation_span_s = 0.0
        self._rate_observations.clear()
        self.fatal_reason = None

    def discard_forward_gap_batch(self, raw_times_us):
        """Drop a forward-gap batch and arm the next batch for re-anchoring.

        CRC is one possible cause, but a forward gap without a fresh CRC error
        is also recoverable for continuous raw capture.  This compatibility
        wrapper validates that the active fault is a forward gap, then uses the
        same new-epoch recovery as every other runtime timestamp fault.
        """
        reason = self.fatal_reason or ''
        if not reason.startswith('system_time_us gap='):
            raise DeviceTimeError(
                'discard recovery requires a latched forward-gap fault')
        if not raw_times_us:
            raise DeviceTimeError('discard recovery requires a non-empty batch')
        recovery_floor_raw_us = int(raw_times_us[-1])
        if recovery_floor_raw_us < 0 or recovery_floor_raw_us >= UINT32_MOD:
            raise DeviceTimeError('discard recovery counter outside uint32')
        self.discard_fault_batch(raw_times_us)

    def _update_rate(self, device_us: int, monotonic_ns: int,
                     mapped_stamp_ns: int):
        """Track device oscillator rate without changing timestamp phase."""
        self._rate_observations.append((device_us, monotonic_ns))
        cutoff_ns = monotonic_ns - RATE_WINDOW_NS
        while (self._rate_observations and
               self._rate_observations[0][1] < cutoff_ns):
            self._rate_observations.popleft()
        if len(self._rate_observations) < 2:
            return
        span_ns = monotonic_ns - self._rate_observations[0][1]
        self.rate_observation_span_s = span_ns * 1e-9
        if (span_ns < RATE_MIN_SPAN_NS or
                self.batches % RATE_UPDATE_BATCHES != 0):
            return

        device_origin, host_origin = self._rate_observations[0]
        xs = [device - device_origin
              for device, _ in self._rate_observations]
        ys = [host - host_origin
              for _, host in self._rate_observations]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denominator = sum((value - x_mean) ** 2 for value in xs)
        if denominator <= 0.0:
            return
        estimate = sum((x - x_mean) * (y - y_mean)
                       for x, y in zip(xs, ys)) / denominator
        estimate_ppm = (estimate / 1000.0 - 1.0) * 1_000_000.0
        self.rate_estimate_ppm = estimate_ppm
        if not math.isfinite(estimate) or abs(estimate_ppm) > RATE_LIMIT_PPM:
            self.rate_rejections += 1
            self.consecutive_rate_rejections += 1
            if self.consecutive_rate_rejections >= self.rate_rejection_limit:
                self._fatal(
                    "device/host rate estimate rejected %d consecutive times: "
                    "estimate=%+.3f ppm limit=%.3f ppm"
                    % (self.consecutive_rate_rejections, estimate_ppm,
                       RATE_LIMIT_PPM))
            return

        self.consecutive_rate_rejections = 0
        new_scale = (self.scale_ns_per_us * (1.0 - RATE_SMOOTHING) +
                     estimate * RATE_SMOOTHING)
        # Preserve the current mapped phase.  Only future cadence changes.
        self.anchor_device_us = device_us
        self.anchor_stamp_ns = mapped_stamp_ns
        self.scale_ns_per_us = new_scale
        self.rate_updates += 1

    @staticmethod
    def _percentile(values, fraction):
        ordered = sorted(values)
        index = int(math.ceil(fraction * len(ordered))) - 1
        return float(ordered[max(0, min(index, len(ordered) - 1))])

    def report(self) -> str:
        if self.fatal_reason is not None:
            return "device_time=FAULT(%s)" % self.fatal_reason
        if not self.samples:
            return "device_time=waiting"
        period = "period_us=n/a"
        if self.period_us:
            period = ("period_us(min/median/p95/max)=%.0f/%.0f/%.0f/%.0f"
                      % (min(self.period_us), statistics.median(self.period_us),
                         self._percentile(self.period_us, 0.95),
                         max(self.period_us)))
        residual = ("arrival_residual_ms(median/p95/max)=%.3f/%.3f/%.3f"
                    % (statistics.median(self.arrival_residual_ms),
                       self._percentile(self.arrival_residual_ms, 0.95),
                       max(self.arrival_residual_ms)))
        applied_ppm = (self.scale_ns_per_us / 1000.0 - 1.0) * 1_000_000.0
        rate = ("rate_ppm(applied/estimate)=%.3f/%.3f rate_updates=%d "
                "rate_rejections=%d reject_streak=%d rate_span_s=%.1f "
                "host_sample_us_max=%.1f"
                % (applied_ppm, self.rate_estimate_ppm, self.rate_updates,
                   self.rate_rejections, self.consecutive_rate_rejections,
                   self.rate_observation_span_s,
                   self.host_clock_sample_span_ns_max * 1e-3))
        return ("device_time=OK batches=%d samples=%d batch_max=%d "
                "span_max_us=%d wraps=%d gap_events=%d "
                "fault_events=%d fault_batches=%d fault_samples=%d "
                "reanchors_armed=%d reanchors_completed=%d "
                "resets=%d duplicates=%d "
                "discard_reanchors=%d %s %s %s"
                % (self.batches, self.samples, self.batch_size_max,
                   self.batch_span_us_max, self.wraps, self.gap_events,
                   self.fault_events, self.fault_batches, self.fault_samples,
                   self.fault_reanchors, self.completed_reanchors,
                   self.reset_events, self.duplicate_events,
                   self.discard_reanchors,
                   period, residual, rate))


def utc_to_epoch_ns(utc_tuple) -> int:
    """(year,month,day,hour,minute,sec,ms) → epoch ns。calendar.timegm 按 UTC
    解释，避免本机时区污染。闰秒 sec=60 按 60 处理（timegm 可接受）。"""
    y, mo, d, h, mi, s, ms = utc_tuple
    sec = calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0))
    return sec * 1_000_000_000 + int(ms) * 1_000_000


class StampPolicy:
    """决定每条样本的 header.stamp。

    stamp_source:
      'system_time' HI83 device counter mapped to CLOCK_REALTIME (default).
      'utc'     报文 UTC。未同步/UTC 非法时按 drop_on_invalid_utc：
                True → 丢弃该样本；False → 退化用到达时刻（带告警）。
      'arrival' 一律用到达时刻（调试用）。
    返回 (stamp_ns | None, source_str)；None 表示丢弃。
    """

    def __init__(self, stamp_source: str = "system_time",
                 drop_on_invalid_utc: bool = True,
                 device_time_max_gap_s: float = 1.0,
                 realtime_step_limit_ms: float = 5.0,
                 expected_period_us: int = 2000,
                 host_clock_sample_max_span_ms: float = 1.0,
                 future_stamp_limit_ms: float = 50.0,
                 rate_rejection_limit: int = 3):
        if stamp_source not in ("system_time", "utc", "arrival"):
            raise ValueError(
                "stamp_source must be 'system_time', 'utc', or 'arrival'")
        self.stamp_source = stamp_source
        self.drop_on_invalid_utc = drop_on_invalid_utc
        self.device_mapper = DeviceTimeMapper(
            device_time_max_gap_s, realtime_step_limit_ms,
            expected_period_us, host_clock_sample_max_span_ms,
            future_stamp_limit_ms, rate_rejection_limit)

    def stamp_batch(self, samples, arrival_realtime_ns: int,
                    arrival_monotonic_ns: int,
                    host_clock_sample_span_ns: int = 0):
        """Stamp one decoded ``ser.read`` batch without collapsing cadence."""
        if self.stamp_source == "system_time":
            stamps = self.device_mapper.map_batch(
                [sample.system_time_us for sample in samples],
                arrival_realtime_ns, arrival_monotonic_ns,
                host_clock_sample_span_ns)
            return list(zip(stamps, ["system_time"] * len(stamps)))
        return [self.stamp(sample, arrival_realtime_ns) for sample in samples]

    def stamp(self, sample, arrival_ns: int):
        if self.stamp_source == "arrival":
            return arrival_ns, "arrival"
        if self.stamp_source == "system_time":
            raise ValueError("system_time mode requires stamp_batch()")
        if sample.utc_synced and sample.utc_valid():
            return utc_to_epoch_ns(sample.utc), "utc"
        if self.drop_on_invalid_utc:
            return None, "dropped"
        return arrival_ns, "arrival_fallback"


class StampDiag:
    """[stamp diag] 统计窗口。

    记录offset=serial-read-arrival minus stamp（utc/system_time样本），输出统计、
    source、utc_synced和CRC计数。system_time模式下这是软件锚点/USB批读观测，
    不能单独证明LiDAR-IMU同步精度。
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.reset()
        self.total_published = 0
        self.total_dropped = 0

    def reset(self):
        with self._lock:
            self._t = []        # arrival 秒（相对窗口首样本）
            self._off = []      # offset ms
            self._n_pub = 0
            self._n_drop = 0
            self._n_synced = 0
            self._n_seen = 0
            self._t0_ns = None
            self._arr_first = None
            self._arr_last = None

    def add(self, arrival_ns: int, stamp_ns, source: str, synced: bool):
        with self._lock:
            self._n_seen += 1
            if synced:
                self._n_synced += 1
            if source == "dropped":
                self._n_drop += 1
                self.total_dropped += 1
                return
            self._n_pub += 1
            self.total_published += 1
            if self._arr_first is None:
                self._arr_first = arrival_ns
            self._arr_last = arrival_ns
            if source in ("utc", "system_time"):
                if self._t0_ns is None:
                    self._t0_ns = arrival_ns
                self._t.append((arrival_ns - self._t0_ns) * 1e-9)
                self._off.append((arrival_ns - stamp_ns) * 1e-6)

    def report(self, frames_ok: int, crc_errors: int, resyncs: int) -> str:
        with self._lock:
            n = len(self._off)
            window_s = ((self._arr_last - self._arr_first) * 1e-9
                        if (self._arr_first is not None and self._n_pub >= 2)
                        else 0.0)
            rate = (self._n_pub / window_s) if window_s > 0 else 0.0
            if n >= 2:
                mean = sum(self._off) / n
                var = sum((x - mean) ** 2 for x in self._off) / (n - 1)
                std = math.sqrt(max(var, 0.0))
                lo, hi = min(self._off), max(self._off)
                # 最小二乘斜率 → ms/min
                tm = sum(self._t) / n
                om = mean
                denom = sum((t - tm) ** 2 for t in self._t)
                slope = (sum((t - tm) * (o - om)
                             for t, o in zip(self._t, self._off)) / denom
                         if denom > 0 else 0.0)
                drift = slope * 60.0
                core = ("offset(arrival-stamp): mean=%.2fms std=%.3fms "
                        "min=%.2f max=%.2f | drift=%+.3fms/min"
                        % (mean, std, lo, hi, drift))
            else:
                core = "offset: n/a (no utc-stamped samples)"
            synced_pct = (100.0 * self._n_synced / self._n_seen
                          if self._n_seen else 0.0)
            msg = ("[stamp diag] n=%d rate=%.1fHz | %s | utc_synced=%.1f%% | "
                   "drop=%d(win)/%d(total) | frames_ok=%d crc_err=%d resync=%d"
                   % (self._n_pub, rate, core, synced_pct,
                      self._n_drop, self.total_dropped,
                      frames_ok, crc_errors, resyncs))
            self.reset()
            return msg
