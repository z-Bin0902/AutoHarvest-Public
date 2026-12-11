"""Playback changes wall scheduling only; source headers/clocks stay original."""
import math
import time

def playback_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or not 0.25 <= rate <= 4.0:
        raise ValueError('回放倍速必须在 0.25 到 4 之间。')
    return rate

def target_ns(origin_ns, record_ns, first_record_ns, rate):
    # Integer subtraction before conversion preserves epoch nanosecond precision.
    return origin_ns + round((record_ns - first_record_ns) / rate)

def wait_until(target):
    while True:
        remaining = (target - time.monotonic_ns()) / 1e9
        if remaining <= 0:
            return
        time.sleep(min(remaining, 1.0))
