"""Conservative software brightness control for an 8-bit Bayer image stream.

No ROS or image-processing dependencies. Gain-only mode never writes exposure.
A fault freezes further SDK writes until a new controller is attached explicitly.
"""
from dataclasses import dataclass
import math
import time
import weakref


@dataclass(frozen=True)
class AutoGainConfig:
    target: float = 100.0
    deadband: float = 10.0
    roi: tuple = (0.05, 0.10, 0.95, 0.90)
    gain_min: float = 0.0
    gain_max: float = 30.0
    step_up: float = 1.0
    step_down: float = 2.0
    interval_s: float = 0.5
    highlight_limit: float = 235.0
    max_saturation: float = 0.005
    max_call_ms: float = 20.0
    fixed_exposure_us: float = 4000.0
    auto_exposure: bool = False
    exposure_min_us: float = 4000.0
    exposure_max_us: float = 15000.0
    exposure_step_up_us: float = 2000.0
    exposure_step_down_us: float = 3000.0


class AutoGainController:
    """Run update in the camera acquisition thread, after returning its buffer."""

    def __init__(self, config=None):
        self.config = config or AutoGainConfig()
        self._cam = None
        self._last_sample = None
        self._s = dict(
            enabled=True, healthy=True, state='detached', reason='',
            actual_gain=None, actual_exposure_us=None, requested_gain=None,
            requested_exposure_us=None, last_control='none',
            median=None, p95=None, saturation=None, control_call_ms=0.0,
            update_count=0, write_count=0, sample_count=0,
            slow_control_count=0, consecutive_slow_controls=0,
            effective_gain_min=None, effective_gain_max=None,
            effective_exposure_min_us=None, effective_exposure_max_us=None)

    def snapshot(self):
        return dict(self._s)

    def _fault(self, reason):
        self._s.update(healthy=False, state='fault', reason=str(reason))
        return self.snapshot()

    def _validate_config(self):
        c = self.config
        numeric = (c.target, c.deadband, c.gain_min, c.gain_max, c.step_up,
                   c.step_down, c.interval_s, c.highlight_limit,
                   c.max_saturation, c.max_call_ms, c.fixed_exposure_us,
                   c.exposure_min_us, c.exposure_max_us,
                   c.exposure_step_up_us, c.exposure_step_down_us)
        if not all(math.isfinite(float(v)) for v in numeric):
            raise ValueError('configuration values must be finite')
        if not (0 <= c.target <= 255 and 0 <= c.deadband <= 255):
            raise ValueError('target and deadband must be in [0, 255]')
        if c.gain_min > c.gain_max:
            raise ValueError('gain_min exceeds gain_max')
        if min(c.step_up, c.step_down, c.interval_s, c.max_call_ms) <= 0:
            raise ValueError('steps, interval and call budget must be positive')
        if not (0 < c.highlight_limit <= 255 and 0 <= c.max_saturation <= 1):
            raise ValueError('invalid highlight or saturation limit')
        if not isinstance(c.auto_exposure, bool):
            raise ValueError('auto_exposure must be a boolean')
        if not c.auto_exposure and c.fixed_exposure_us != 4000.0:
            raise ValueError('gain-only mode requires fixed exposure of 4000 us')
        if not 0 < c.exposure_min_us <= c.exposure_max_us:
            raise ValueError('invalid configured exposure range')
        if min(c.exposure_step_up_us, c.exposure_step_down_us) <= 0:
            raise ValueError('exposure steps must be positive')
        x0, y0, x1, y1 = c.roi
        if not all(math.isfinite(float(v)) for v in c.roi):
            raise ValueError('ROI must be finite')
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError('ROI must be normalized x0,y0,x1,y1')

    def _call(self, cam, name, *args):
        start = time.monotonic()
        try:
            return getattr(cam, name)(*args)
        except Exception as exc:
            raise RuntimeError('{} failed: {}'.format(name, exc)) from exc
        finally:
            self._s['control_call_ms'] += (time.monotonic() - start) * 1000.0

    def _check_call_budget(self):
        if self._s['control_call_ms'] <= self.config.max_call_ms:
            return False
        self._s['slow_control_count'] += 1
        self._s['consecutive_slow_controls'] += 1
        reason = 'camera control exceeded {:.1f} ms budget'.format(self.config.max_call_ms)
        if self._s['consecutive_slow_controls'] >= 3:
            raise RuntimeError(reason + ' for 3 consecutive cycles')
        # No more SDK calls in this cycle. Give acquisition an extra interval
        # before retrying; a successful readback was already validated above.
        self._last_sample = time.monotonic() + self.config.interval_s
        self._s.update(state='throttled', reason=reason + '; backing off one interval')
        return True

    @staticmethod
    def _auto_is_off(value):
        try:
            return int(value) == 0
        except (TypeError, ValueError):
            return str(getattr(value, 'value_nick', value)).lower() in (
                'off', 'arv_auto_off')

    def _read_controls(self, cam):
        gain = float(self._call(cam, 'get_gain'))
        exposure = float(self._call(cam, 'get_exposure_time'))
        self._s.update(actual_gain=gain, actual_exposure_us=exposure)
        if not (math.isfinite(gain) and math.isfinite(exposure)):
            raise RuntimeError('non-finite camera gain/exposure readback')
        lo, hi = self._s['effective_gain_min'], self._s['effective_gain_max']
        if not lo - 1e-6 <= gain <= hi + 1e-6:
            raise RuntimeError('gain readback {:.3f} is outside [{:.3f}, {:.3f}]'.format(
                gain, lo, hi))
        if self.config.auto_exposure:
            lo, hi = (self._s['effective_exposure_min_us'],
                      self._s['effective_exposure_max_us'])
            if not lo - 1e-6 <= exposure <= hi + 1e-6:
                raise RuntimeError('exposure readback {:.3f} us is outside [{:.3f}, {:.3f}]'.format(
                    exposure, lo, hi))
        elif abs(exposure - self.config.fixed_exposure_us) > 1.0:
            raise RuntimeError('exposure readback {:.3f} us differs from fixed 4000 us'.format(
                exposure))
        return gain, exposure

    def attach(self, cam):
        """Read capabilities and controls; no camera settings are changed."""
        self._cam = None
        self._last_sample = None
        self._s.update(healthy=True, state='attaching', reason='', control_call_ms=0.0,
                       consecutive_slow_controls=0)
        try:
            self._cam = weakref.ref(cam)
            self._validate_config()
            bounds = self._call(cam, 'get_gain_bounds')
            lo, hi = map(float, bounds)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise RuntimeError('invalid camera gain bounds')
            lo, hi = max(lo, self.config.gain_min), min(hi, self.config.gain_max)
            if lo > hi:
                raise RuntimeError('configured and camera gain ranges do not intersect')
            self._s.update(effective_gain_min=lo, effective_gain_max=hi)
            if self.config.auto_exposure:
                lo, hi = map(float, self._call(cam, 'get_exposure_time_bounds'))
                if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
                    raise RuntimeError('invalid camera exposure bounds')
                lo = max(lo, self.config.exposure_min_us)
                hi = min(hi, self.config.exposure_max_us)
                if lo > hi:
                    raise RuntimeError('configured and camera exposure ranges do not intersect')
            else:
                lo = hi = self.config.fixed_exposure_us
            self._s.update(effective_exposure_min_us=lo, effective_exposure_max_us=hi)
            for name in ('get_gain_auto', 'get_exposure_time_auto'):
                # Aravis names the exposure getter get_exposure_time_auto.
                # Some adapters expose get_exposure_auto instead.
                if name == 'get_exposure_time_auto' and not hasattr(cam, name):
                    name = 'get_exposure_auto'
                if hasattr(cam, name) and not self._auto_is_off(self._call(cam, name)):
                    raise RuntimeError('{} must be off'.format(name))
            self._read_controls(cam)
            # Capability initialization occurs before acquisition; the runtime
            # control-call budget is enforced by update(), including its reads.
            self._s.update(state='ready', reason='')
            return self.snapshot()
        except Exception as exc:
            return self._fault(exc)

    @staticmethod
    def _quantile(histogram, count, quantile):
        rank = max(1, math.ceil(count * quantile))
        total = 0
        for value, frequency in enumerate(histogram):
            total += frequency
            if total >= rank:
                return float(value)
        return 255.0

    def _sample(self, msg):
        encoding = str(msg.encoding).lower()
        if encoding not in ('bayer_rggb8', 'bayer_bggr8', 'bayer_gbrg8', 'bayer_grbg8'):
            raise ValueError('expected an 8-bit Bayer image, got {}'.format(encoding))
        width, height, stride = int(msg.width), int(msg.height), int(msg.step)
        if width < 2 or height < 2 or stride < width:
            raise ValueError('invalid image dimensions or row stride')
        try:
            raw = memoryview(msg.data).cast('B')
        except TypeError:
            raw = memoryview(bytes(msg.data))
        if len(raw) < height * stride:
            raise ValueError('image data is shorter than height times step')
        roi = self.config.roi
        # Align on even sensor coordinates and include all four Bayer phases.
        x0 = (int(width * roi[0]) + 1) // 2 * 2
        y0 = (int(height * roi[1]) + 1) // 2 * 2
        x1, y1 = int(width * roi[2]) // 2 * 2, int(height * roi[3]) // 2 * 2
        columns, rows = (x1 - x0) // 2, (y1 - y0) // 2
        if columns <= 0 or rows <= 0:
            raise ValueError('ROI has no complete 2x2 Bayer blocks')
        nx, ny = min(columns, 32), min(rows, 24)
        block_hist, raw_hist = [0] * 256, [0] * 256
        saturated = 0
        for j in range(ny):
            y = y0 + 2 * (j * rows // ny)
            for i in range(nx):
                x = x0 + 2 * (i * columns // nx)
                offset = y * stride + x
                values = (raw[offset], raw[offset + 1],
                          raw[offset + stride], raw[offset + stride + 1])
                block_hist[(sum(values) + 2) // 4] += 1
                for value in values:
                    raw_hist[value] += 1
                    saturated += value >= 250
        count = nx * ny
        return dict(median=self._quantile(block_hist, count, 0.5),
                    p95=self._quantile(raw_hist, 4 * count, 0.95),
                    saturation=saturated / (4 * count), sample_count=4 * count)

    def update(self, cam, msg, frame_monotonic_s=None):
        """Return a status event per sampled frame, or None when rate-limited/frozen.

        Invalid or stale frames are skipped. An SDK error, readback mismatch,
        repeated slow control calls or unexpected control changes freeze automatic
        writes. An isolated slow successful cycle backs off and may recover.
        """
        if not self._s['healthy']:
            return None
        if cam is None or self._cam is None or self._cam() is not cam:
            return self._fault('camera is not attached or changed')
        try:
            now = time.monotonic()
            if self._last_sample is not None and now - self._last_sample < self.config.interval_s:
                return None
            self._last_sample = now
            self._s['control_call_ms'] = 0.0
            self._s['last_control'] = 'none'
            if frame_monotonic_s is not None:
                age = now - float(frame_monotonic_s)
                if not math.isfinite(age) or age < -0.05 or age > max(0.5, self.config.interval_s):
                    self._s.update(state='skipped', reason='stale or invalid frame timestamp')
                    return self.snapshot()
            try:
                metrics = self._sample(msg)
            except Exception as exc:
                self._s.update(state='skipped', reason='invalid frame: {}'.format(exc))
                return self.snapshot()
            self._s.update(metrics)
            self._s['update_count'] += 1
            previous_gain = self._s['actual_gain']
            previous_exposure = self._s['actual_exposure_us']
            gain, exposure = self._read_controls(cam)
            c = self.config
            if c.auto_exposure and (
                    abs(gain - previous_gain) > 1e-6 or
                    abs(exposure - previous_exposure) > 1e-6):
                raise RuntimeError('gain/exposure changed outside this controller')
            if self._check_call_budget():
                return self.snapshot()
            lo, hi = self._s['effective_gain_min'], self._s['effective_gain_max']
            exp_lo, exp_hi = (self._s['effective_exposure_min_us'],
                              self._s['effective_exposure_max_us'])
            direction, reason = 0, 'brightness within deadband'
            if self._s['p95'] >= c.highlight_limit or self._s['saturation'] > c.max_saturation:
                direction, reason = -1, 'highlight protection'
            elif self._s['median'] > c.target + c.deadband:
                direction, reason = -1, 'ROI too bright'
            elif self._s['median'] < c.target - c.deadband:
                if (self._s['p95'] >= c.highlight_limit - c.deadband or
                        self._s['saturation'] > c.max_saturation / 2):
                    reason = 'highlight headroom'
                else:
                    direction, reason = 1, 'ROI too dark'
            requested, requested_exposure = gain, exposure
            control = 'none'
            if direction > 0:
                if c.auto_exposure and exposure < exp_hi - 1.0:
                    requested_exposure = min(exp_hi, exposure + c.exposure_step_up_us)
                    control = 'exposure'
                elif gain < hi - 0.1:
                    requested = min(hi, gain + c.step_up)
                    control = 'gain'
            elif direction < 0:
                if gain > lo + 0.1:
                    requested = max(lo, gain - c.step_down)
                    control = 'gain'
                elif c.auto_exposure and exposure > exp_lo + 1.0:
                    requested_exposure = max(exp_lo, exposure - c.exposure_step_down_us)
                    control = 'exposure'
            self._s.update(requested_gain=requested,
                           requested_exposure_us=requested_exposure)
            if control == 'none':
                state = 'hold'
                if direction:
                    prefix = 'controls' if c.auto_exposure else 'gain'
                    state = prefix + ('_min' if direction < 0 else '_max')
                    reason += '; ' + prefix + ' limit reached'
                self._s.update(state=state, reason=reason, consecutive_slow_controls=0)
                return self.snapshot()
            self._s['write_count'] += 1
            self._s['last_control'] = control
            if control == 'exposure':
                self._call(cam, 'set_exposure_time', requested_exposure)
            else:
                self._call(cam, 'set_gain', requested)
            actual_gain, actual_exposure = self._read_controls(cam)
            if control == 'gain':
                if abs(actual_exposure - exposure) > 1e-6:
                    raise RuntimeError('exposure changed during gain write')
                if abs(actual_gain - gain) < 1e-6:
                    raise RuntimeError('gain write had no effect; automatic writes frozen')
                if abs(actual_gain - requested) > 0.1:
                    raise RuntimeError('gain readback {:.3f} differs from request {:.3f}'.format(
                        actual_gain, requested))
            else:
                if abs(actual_gain - gain) > 1e-6:
                    raise RuntimeError('gain changed during exposure write')
                if abs(actual_exposure - exposure) < 1e-6:
                    raise RuntimeError('exposure write had no effect; automatic writes frozen')
                if abs(actual_exposure - requested_exposure) > 1.0:
                    raise RuntimeError('exposure readback {:.3f} differs from request {:.3f} us'.format(
                        actual_exposure, requested_exposure))
            if self._check_call_budget():
                return self.snapshot()
            self._s.update(state='adjusted', reason=reason, consecutive_slow_controls=0)
            return self.snapshot()
        except Exception as exc:
            return self._fault(exc)
