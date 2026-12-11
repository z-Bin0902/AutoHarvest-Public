import csv
from collections import defaultdict
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import time

import pytest
import yaml


@pytest.mark.parametrize('overflow', [False, True])
def test_serialized_capture_and_explicit_overflow(tmp_path, monkeypatch, overflow):
    import rclpy
    from ament_index_python.packages import get_package_prefix
    from rclpy.context import Context
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message, serialize_message
    from std_msgs.msg import String

    monkeypatch.setenv('ROS_DOMAIN_ID', str(129 + os.getpid() % 45))
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    topics = ['/camera/image_raw', '/iv_points', '/imu/data', '/diagnostics']
    qos = {t: dict(history='keep_last', depth=128, reliability='reliable', durability='volatile') for t in topics}
    profile = tmp_path/'qos.yaml'
    profile.write_text(yaml.safe_dump(qos))
    out = tmp_path/'rosbag2'
    exe = Path(get_package_prefix('autohar_data_capture'))/'lib/autohar_data_capture/timestamped_recorder'
    command = [str(exe), '--output', str(out), '--qos-profile-overrides-path', str(profile),
               '--max-cache-size', '1' if overflow else '16777216', '--max-bag-size', '1048576']
    for t in topics:
        command += ['--topic', t+'=std_msgs/msg/String']
    ctx = Context()
    rclpy.init(args=[], context=ctx)
    node = Node('capture_fixture', context=ctx, enable_rosout=False)
    reference_dir = tmp_path/'standard_rosbag'
    child = reference = None
    try:
        pubs = {t: node.create_publisher(String, t, 128) for t in topics}
        if not overflow:
            reference = subprocess.Popen(['ros2','bag','record','--storage','sqlite3',
                '--storage-preset-profile','resilient','--qos-profile-overrides-path',str(profile),
                '--output',str(reference_dir),*topics], start_new_session=True)
        child = subprocess.Popen(command)
        deadline = time.monotonic()+15
        number = 1 if overflow else 2
        while not all(p.get_subscription_count() == number for p in pubs.values()):
            assert child.poll() is None and (reference is None or reference.poll() is None)
            assert time.monotonic() < deadline
            time.sleep(.02)
        for t in topics:
            assert [x.node_name for x in node.get_subscriptions_info_by_topic(t)] == ['rosbag2_recorder']*number
        expected = defaultdict(list)
        for i in range(1 if overflow else 24):
            for t, pub in pubs.items():
                msg = String(data=str(i)+t+('f'*524288 if t == topics[0] else ''))
                expected[t].append(serialize_message(msg))
                pub.publish(msg)
        if overflow:
            assert child.wait(timeout=10) == 1
        else:
            for directory in (out, reference_dir):
                deadline = time.monotonic()+12
                while time.monotonic() < deadline:
                    count = 0
                    for file in directory.glob('*.db3'):
                        with sqlite3.connect(file.as_uri()+'?mode=ro', uri=True) as db:
                            if db.execute("SELECT 1 FROM sqlite_master WHERE name='messages'").fetchone():
                                count += db.execute('SELECT COUNT(*) FROM messages').fetchone()[0]
                    if count == 96:
                        break
                    time.sleep(.03)
                assert count == 96
            os.killpg(reference.pid, signal.SIGINT)
            assert reference.wait(timeout=10) == 0
            child.send_signal(signal.SIGINT)
            assert child.wait(timeout=10) == 0
        result = yaml.safe_load((out/'capture_result.yaml').read_text())
        assert result['complete'] is (not overflow)
        if overflow:
            assert 'capacity' in result['error'] and result['accepted'] == 0
            return
        from timestamp_lineage import reconcile
        meta = yaml.safe_load((out/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        splits = meta['relative_file_paths']
        assert len(splits) > 1
        saved = defaultdict(list)
        for name in splits:
            with sqlite3.connect((out/name).as_uri()+'?mode=ro&immutable=1', uri=True) as db:
                for t, data in db.execute('SELECT t.name,m.data FROM messages m JOIN topics t ON m.topic_id=t.id ORDER BY m.id'):
                    saved[t].append(data)
        # Compare two independent DDS processes including transport padding, then compare
        # decoded values with each message at the publisher, before transport.
        reference_cdr = defaultdict(list)
        for file in sorted(reference_dir.glob('*.db3')):
            with sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1', uri=True) as db:
                for topic, blob in db.execute('SELECT t.name,m.data FROM messages m JOIN topics t ON m.topic_id=t.id ORDER BY m.id'):
                    reference_cdr[topic].append(blob)
        for t in topics:
            assert len(saved[t]) == len(reference_cdr[t]) == len(expected[t])
            for original, captured, standard in zip(expected[t], saved[t], reference_cdr[t]):
                assert len(captured) == len(standard) and captured == standard
                assert deserialize_message(captured,String).data == deserialize_message(original,String).data
        report = reconcile(out,splits)
        assert set(report['topics']) == set(topics) and sum(report['topics'].values()) == 96
        rows = list(csv.DictReader((out/'timestamp_lineage.csv').open()))
        assert all(int(row['bag_ns']) > 0 for row in rows)
        ledger = out/'timestamp_lineage.csv'
        lines = ledger.read_text().splitlines(keepends=True)
        ledger.write_text(''.join(lines[:-1]))
        with pytest.raises(ValueError, match='length disagreement'):
            reconcile(out,splits)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        if reference is not None and reference.poll() is None:
            os.killpg(reference.pid, signal.SIGINT)
            reference.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown(context=ctx)
