"""Admission of recorded input at the source clock boundary."""
import time

REQUIRED = {
    'image': {'segformer', 'semantic_mapping'},
    'cloud': {'semantic_mapping'},
    'imu': {'semantic_navigation'},
    'gnss': {'semantic_navigation'},
}


def evaluate(readers, matched, receipt_publishers, receipt, recording):
    reasons = []
    for kind, names in readers.items():
        expected = REQUIRED[kind] | ({'rosbag2_recorder'} if recording else set())
        for name in sorted(expected):
            count = names.count(name)
            if count != 1:
                reasons.append(f'{kind}: {name} has {count} subscriptions, expected one')
        if matched[kind] < len(names):
            reasons.append(f'{kind}: writer matched {matched[kind]} of {len(names)} discovered readers')
    if receipt_publishers != ['semantic_navigation']:
        reasons.append('navigation receipt must have one named source')
    if receipt is None:
        reasons.append('waiting for navigation receipt from this run')
    elif tuple(receipt) != (0, 0):
        reasons.append('navigation has already consumed input before replay')
    return reasons


def await_consumers(node, pubs, topics, recording, receipt, spin, timeout=30.0):
    start = time.monotonic()
    while True:
        spin(node, timeout_sec=.05)
        readers = {k: sorted(i.node_name for i in node.get_subscriptions_info_by_topic(topics[k]))
                   for k in pubs}
        matched = {k: p.get_subscription_count() for k, p in pubs.items()}
        sources = sorted(i.node_name for i in node.get_publishers_info_by_topic('/semantic_navigation/receipt'))
        counts = receipt()
        reasons = evaluate(readers, matched, sources, counts, recording)
        elapsed = time.monotonic() - start
        if not reasons or elapsed >= timeout or (counts is not None and any(counts)):
            return dict(ready=not reasons, readers=readers, writer_matched=matched, receipt_sources=sources,
                        navigation_receipt=counts, reasons=reasons, wait_s=elapsed)
