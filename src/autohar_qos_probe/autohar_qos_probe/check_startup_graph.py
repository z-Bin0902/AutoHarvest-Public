"""Check a complete startup graph in one DDS participant; never enable hardware."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import rclpy
from .check_topic_qos import describe, mismatch_reasons, node_matches


RECORDER = re.compile(r'/?rosbag2_recorder(?:_[A-Za-z0-9-]+)?')


def topic_pair(value):
    topic, separator, type_name = value.partition('=')
    if not separator or not topic.startswith('/') or not type_name:
        raise argparse.ArgumentTypeError('expected /topic=package/msg/Type')
    return topic, type_name


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('publisher', 'optional-publisher', 'recorder-topic', 'service'):
        parser.add_argument('--'+option, action='append', type=topic_pair, default=[])
    parser.add_argument('--qos', nargs=4, action='append', default=[],
                        metavar=('TOPIC', 'ENDPOINT', 'NODE_REGEX', 'DEPTH'))
    parser.add_argument('--timeout-s', type=float, default=30.)
    parser.add_argument('--output')
    parser.add_argument('--fault-file')
    parser.add_argument('--stop-file')
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error('timeout must be finite and positive')
    if not any((args.publisher, args.qos, args.recorder_topic, args.service)):
        parser.error('at least one required check is necessary')
    try:
        args.qos = [(t, e, re.compile(p), int(d)) for t, e, p, d in args.qos]
        if any(not t.startswith('/') or e not in ('publisher', 'subscription') or d <= 0
               for t, e, p, d in args.qos):
            raise ValueError('invalid QoS topic, endpoint or depth')
    except (ValueError, re.error) as exc:
        parser.error(str(exc))
    return args


def inspect_graph(node, args):
    """Recheck every condition on every pass; never latch a disappeared endpoint."""
    errors, selected = [], []
    types = dict(node.get_topic_names_and_types())
    for topic, expected in args.publisher + args.optional_publisher:
        actual = set(types.get(topic, []))
        ready = actual == {expected} and node.count_publishers(topic) > 0
        if ready:
            selected.append(topic)
        elif (topic, expected) in args.publisher:
            errors.append('%s: required publisher/type missing or ambiguous (%s)' %
                          (topic, sorted(actual)))
    for topic, endpoint, pattern, depth in args.qos:
        query = (node.get_publishers_info_by_topic if endpoint == 'publisher'
                 else node.get_subscriptions_info_by_topic)
        matching = [i for i in query(topic) if node_matches(i, pattern)]
        if len(matching) != 1:
            errors.append('%s %s %s: matching endpoint count %d, expected 1' %
                          (topic, endpoint, pattern.pattern, len(matching)))
        else:
            reasons = mismatch_reasons(matching[0], depth)
            if reasons:
                errors.append('%s %s: %s; %s' %
                              (topic, endpoint, '; '.join(reasons), describe(matching[0])))
    if args.recorder_topic:
        recorders = [(name, namespace) for name, namespace in node.get_node_names_and_namespaces()
                     if RECORDER.fullmatch(name) or
                     RECORDER.fullmatch(namespace.rstrip('/')+'/'+name)]
        if len(recorders) != 1:
            errors.append('recorder node count %d, expected exactly 1' % len(recorders))
        else:
            subscriptions = dict(node.get_subscriber_names_and_types_by_node(*recorders[0]))
            for topic, expected in args.recorder_topic:
                if set(subscriptions.get(topic, [])) != {expected}:
                    errors.append('recorder missing/wrong subscription: %s (%s)' % (topic, expected))
    services = dict(node.get_service_names_and_types()) if args.service else {}
    for topic, expected in args.service:
        if set(services.get(topic, [])) != {expected}:
            errors.append('required service/type missing or ambiguous: '+topic)
    return errors, selected


def abort_reason(args):
    if args.stop_file and Path(args.stop_file).exists():
        return 'startup stop requested'
    if args.fault_file:
        try:
            if Path(args.fault_file).stat().st_size:
                return 'capture guard fault exists'
        except FileNotFoundError:
            pass
    return None


def main(argv=None):
    args = parse_args(argv)
    rclpy.init(args=[])
    node = rclpy.create_node('autohar_startup_probe_%d' % os.getpid())
    deadline = time.monotonic()+args.timeout_s
    errors = ['startup graph not observed']
    try:
        while time.monotonic() < deadline:
            reason = abort_reason(args)
            if reason:
                errors = [reason]
                break
            errors, selected = inspect_graph(node, args)
            if not errors:
                reason = abort_reason(args)
                if reason:
                    errors = [reason]
                    break
                result = dict(ready=True, selected_topics=selected,
                              skipped_optional=[t for t, _ in args.optional_publisher if t not in selected],
                              qos_checks=len(args.qos), recorder_topics=len(args.recorder_topic))
                if args.output:
                    target = Path(args.output)
                    temporary = target.with_name(target.name+'.tmp.'+str(os.getpid()))
                    temporary.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
                    temporary.replace(target)
                print(json.dumps(result, sort_keys=True))
                return 0
            rclpy.spin_once(node, timeout_sec=min(.1, max(0., deadline-time.monotonic())))
    except (OSError, RuntimeError) as exc:
        errors = ['startup graph probe failed: '+str(exc)]
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    for error in errors:
        print(error, file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
