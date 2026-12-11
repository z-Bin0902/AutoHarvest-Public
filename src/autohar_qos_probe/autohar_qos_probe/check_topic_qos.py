#!/usr/bin/env python3
"""Fail closed unless a named ROS 2 endpoint exposes the required QoS."""

import argparse
import os
import re
import sys
import time

import rclpy
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    ReliabilityPolicy,
)


def endpoint_fqn(info):
    namespace = (info.node_namespace or '/').rstrip('/')
    return '%s/%s' % (namespace, info.node_name)


def enum_name(value):
    return getattr(value, 'name', str(value))


def describe(info):
    qos = info.qos_profile
    return (
        'node=%s reliability=%s durability=%s history=%s depth=%s' % (
            endpoint_fqn(info), enum_name(qos.reliability),
            enum_name(qos.durability), enum_name(qos.history), qos.depth))


def node_matches(info, node_pattern):
    return (
        node_pattern.fullmatch(info.node_name or '') is not None
        or node_pattern.fullmatch(endpoint_fqn(info)) is not None
    )


def mismatch_reasons(info, min_depth):
    """Check discoverable QoS, treating undisclosed DDS history as unknown."""
    qos = info.qos_profile
    reasons = []
    if qos.reliability != ReliabilityPolicy.RELIABLE:
        reasons.append('reliability is not RELIABLE')
    if qos.durability != DurabilityPolicy.VOLATILE:
        reasons.append('durability is not VOLATILE')

    # DDS discovery does not require peers to share history/history_depth.
    # Humble RMW implementations may therefore expose UNKNOWN and depth=0
    # even when the remote endpoint was constructed as KEEP_LAST depth 128.
    # The installed driver factory and the exact rosbag YAML are checked
    # separately before startup; enforce these fields here only when known.
    if qos.history not in (HistoryPolicy.UNKNOWN, HistoryPolicy.KEEP_LAST):
        reasons.append('known history is not KEEP_LAST')
    depth = int(qos.depth)
    if depth > 0 and depth < min_depth:
        reasons.append('known depth %d is below %d' % (depth, min_depth))
    return reasons


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', required=True)
    parser.add_argument(
        '--endpoint', required=True, choices=('publisher', 'subscription'))
    parser.add_argument('--node-regex', required=True)
    parser.add_argument('--min-depth', type=int, required=True)
    parser.add_argument('--timeout-s', type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.min_depth <= 0:
        parser.error('--min-depth must be positive')
    if args.timeout_s <= 0.0:
        parser.error('--timeout-s must be positive')
    try:
        args.node_pattern = re.compile(args.node_regex)
    except re.error as exc:
        parser.error('invalid --node-regex: %s' % exc)
    return args


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    rclpy.init(args=None)
    node = rclpy.create_node('autohar_qos_probe_%d' % os.getpid())
    observed = []
    matching_count = 0
    mismatch = []
    deadline = time.monotonic() + args.timeout_s
    try:
        while time.monotonic() < deadline:
            if args.endpoint == 'publisher':
                endpoints = node.get_publishers_info_by_topic(args.topic)
            else:
                endpoints = node.get_subscriptions_info_by_topic(args.topic)
            observed = [describe(info) for info in endpoints]
            matching = [
                info for info in endpoints
                if node_matches(info, args.node_pattern)
            ]
            matching_count = len(matching)
            if len(matching) == 1:
                mismatch = mismatch_reasons(matching[0], args.min_depth)
                if not mismatch:
                    print(
                        'QoS OK topic=%s endpoint=%s %s '
                        'history/depth=graph-when-known+static-contract' % (
                            args.topic, args.endpoint,
                            describe(matching[0])))
                    return 0
            else:
                mismatch = [
                    'matching endpoint count is %d, expected exactly 1' %
                    matching_count
                ]
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    print(
        'required QoS endpoint not found: topic=%s endpoint=%s '
        'node_regex=%s required=exactly-one RELIABLE/VOLATILE endpoint; '
        'known history=KEEP_LAST; known depth>=%d' % (
            args.topic, args.endpoint, args.node_regex, args.min_depth),
        file=sys.stderr)
    print('matching_endpoint_count=%d' % matching_count, file=sys.stderr)
    for reason in mismatch:
        print('mismatch: %s' % reason, file=sys.stderr)
    if observed:
        for item in observed:
            print('observed: %s' % item, file=sys.stderr)
    else:
        print('observed: no endpoints', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
