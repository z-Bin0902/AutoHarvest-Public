#!/usr/bin/env python3
"""Classify a recent phc2sys log window for synchronized capture."""

import argparse
from collections import Counter
import math
import re
import sys
import time


OFFSET_RE = re.compile(r"\boffset\s+(-?\d+)\b")
SERVO_RE = re.compile(r"\bs([0-9])\b")
SAMPLE_TIME_RE = re.compile(r"\[([0-9]+\.[0-9]+)\]")
NANOSECONDS_PER_SECOND = 1_000_000_000
FUTURE_TOLERANCE_NS = 2 * NANOSECONDS_PER_SECOND
FATAL_RE = re.compile(
    r"clockcheck|servo.*reset|clock.*step|sanity check",
    re.IGNORECASE,
)


def percentile(sorted_values, fraction):
    index = max(0, math.ceil(fraction * len(sorted_values)) - 1)
    return sorted_values[index]


def longest_run_over(values, limit):
    longest = 0
    current = 0
    for value in values:
        if abs(value) > limit:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def sample_time_ns(line):
    matches = SAMPLE_TIME_RE.findall(line)
    if not matches:
        return None
    seconds, fraction = matches[-1].split(".", 1)
    fraction_ns = int((fraction + "000000000")[:9])
    return int(seconds) * NANOSECONDS_PER_SECOND + fraction_ns


def classify(lines, args):
    records = [(line, sample_time_ns(line)) for line in lines]
    window_seconds = getattr(args, "window_seconds", None)
    cutoff_ns = None
    future_limit_ns = None
    if window_seconds is not None:
        now_monotonic_ns = getattr(args, "now_monotonic_ns", None)
        if now_monotonic_ns is None:
            now_monotonic_ns = time.monotonic_ns()
        cutoff_ns = (
            now_monotonic_ns - window_seconds * NANOSECONDS_PER_SECOND)
        future_limit_ns = now_monotonic_ns + FUTURE_TOLERANCE_NS

    offsets = []
    states = Counter()
    missing_states = 0
    fatal_events = []
    seen_samples = set()
    duplicate_samples = 0
    stale_samples = 0
    stale_fatal_events = 0
    untimed_samples = 0
    future_samples = 0

    for line, timestamp_ns in records:
        stale = (cutoff_ns is not None and timestamp_ns is not None and
                 timestamp_ns < cutoff_ns)
        if FATAL_RE.search(line):
            if stale:
                stale_fatal_events += 1
            else:
                fatal_events.append(line.strip())
        offset_match = OFFSET_RE.search(line)
        if not offset_match:
            continue
        offset = int(offset_match.group(1))
        servo_match = SERVO_RE.search(line)
        state = servo_match.group(1) if servo_match else None
        sample_times = SAMPLE_TIME_RE.findall(line)
        sample_key = None
        if sample_times:
            sample_key = (sample_times[-1], offset, state)
        if sample_key is not None:
            if sample_key in seen_samples:
                duplicate_samples += 1
                continue
            seen_samples.add(sample_key)
        if window_seconds is not None and timestamp_ns is None:
            untimed_samples += 1
            continue
        if stale:
            stale_samples += 1
            continue
        if (future_limit_ns is not None and timestamp_ns is not None and
                timestamp_ns > future_limit_ns):
            future_samples += 1
            continue

        offsets.append(offset)
        if servo_match:
            states[state] += 1
        else:
            missing_states += 1

    reasons = []
    if untimed_samples:
        reasons.append(
            f"{untimed_samples} offset samples lack monotonic timestamp")
    if future_samples:
        reasons.append(
            f"{future_samples} offset samples have future timestamp")
    if len(offsets) < args.min_samples:
        reasons.append(
            f"samples {len(offsets)} below minimum {args.min_samples}")
    if missing_states:
        reasons.append(f"{missing_states} offset samples lack servo state")
    non_s2 = sum(count for state, count in states.items() if state != "2")
    if non_s2:
        reasons.append(f"{non_s2} offset samples are not servo state s2")
    if fatal_events:
        reasons.append(f"{len(fatal_events)} reset/step/sanity events")

    report = {
        "status": "FAIL",
        "window_seconds": window_seconds,
        "samples": len(offsets),
        "duplicate_samples": duplicate_samples,
        "stale_samples": stale_samples,
        "stale_fatal_events": stale_fatal_events,
        "untimed_samples": untimed_samples,
        "future_samples": future_samples,
        "servo_states": ",".join(
            f"s{state}:{count}" for state, count in sorted(states.items())
        ) or "none",
        "fatal_events": len(fatal_events),
        "reasons": reasons,
    }
    if not offsets:
        return report

    absolute = sorted(abs(value) for value in offsets)
    p50 = percentile(absolute, 0.50)
    p95 = percentile(absolute, 0.95)
    p99 = percentile(absolute, 0.99)
    maximum = absolute[-1]
    consecutive = longest_run_over(offsets, args.consecutive_limit_ns)
    report.update({
        "latest_signed_ns": offsets[-1],
        "mean_abs_ns": round(sum(absolute) / len(absolute)),
        "p50_abs_ns": p50,
        "p95_abs_ns": p95,
        "p99_abs_ns": p99,
        "max_abs_ns": maximum,
        "max_consecutive_over_limit": consecutive,
    })

    if p95 > args.fail_p95_ns:
        reasons.append(
            f"p95 {p95}ns exceeds hard limit {args.fail_p95_ns}ns")
    if maximum > args.fail_max_ns:
        reasons.append(
            f"maximum {maximum}ns exceeds hard limit {args.fail_max_ns}ns")
    if consecutive >= args.fail_consecutive_count:
        reasons.append(
            f"{consecutive} consecutive samples exceed "
            f"{args.consecutive_limit_ns}ns")

    if reasons:
        report["status"] = "FAIL"
    elif p95 > args.warn_p95_ns or maximum > args.warn_max_ns:
        report["status"] = "DEGRADED"
    else:
        report["status"] = "GREEN"
    return report


def render(report):
    order = (
        "status", "window_seconds", "samples", "duplicate_samples",
        "stale_samples", "stale_fatal_events", "latest_signed_ns",
        "untimed_samples", "future_samples", "mean_abs_ns",
        "p50_abs_ns", "p95_abs_ns", "p99_abs_ns", "max_abs_ns",
        "max_consecutive_over_limit", "servo_states", "fatal_events",
    )
    fields = [f"{key}={report[key]}" for key in order if key in report]
    if report["reasons"]:
        fields.append("reasons=" + "; ".join(report["reasons"]))
    return " ".join(fields)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-seconds", type=int, required=True)
    parser.add_argument("--min-samples", type=int, required=True)
    parser.add_argument("--warn-p95-ns", type=int, required=True)
    parser.add_argument("--warn-max-ns", type=int, required=True)
    parser.add_argument("--fail-p95-ns", type=int, required=True)
    parser.add_argument("--fail-max-ns", type=int, required=True)
    parser.add_argument("--consecutive-limit-ns", type=int, required=True)
    parser.add_argument("--fail-consecutive-count", type=int, required=True)
    args = parser.parse_args(argv)
    positive = (
        args.window_seconds,
        args.min_samples,
        args.warn_p95_ns,
        args.warn_max_ns,
        args.fail_p95_ns,
        args.fail_max_ns,
        args.consecutive_limit_ns,
        args.fail_consecutive_count,
    )
    if any(value <= 0 for value in positive):
        parser.error("all thresholds must be positive")
    if args.warn_p95_ns > args.fail_p95_ns:
        parser.error("warn p95 cannot exceed fail p95")
    if args.warn_max_ns > args.fail_max_ns:
        parser.error("warn max cannot exceed fail max")
    return args


def main(argv=None):
    args = parse_args(argv)
    report = classify(sys.stdin, args)
    print(render(report))
    return 0 if report["status"] in ("GREEN", "DEGRADED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
