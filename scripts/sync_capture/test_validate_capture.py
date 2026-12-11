import json
from contextlib import closing
from pathlib import Path
import sqlite3
import struct
import sys

import pytest
import yaml


sys.path.insert(0, str(Path(__file__).parent))
import validate_capture  # noqa: E402
from validate_capture import (  # noqa: E402
    EXPECTED_TOPIC_TYPES,
    REQUIRED_TOPICS,
    UNASSOCIATED_CAMERA_EVIDENCE_TOPICS,
    validate,
)


BASE_STAMP_NS = 100_000_000_000
PERIOD_NS = 100_000_000
WORKSPACE = Path(__file__).parents[2]


class CdrWriter:
    def __init__(self):
        self.data = bytearray(b'\x00\x01\x00\x00')

    def _align(self, alignment):
        padding = (-(len(self.data) - 4)) % alignment
        self.data.extend(b'\x00' * padding)

    def _pack(self, format_code, value, alignment):
        self._align(alignment)
        self.data.extend(struct.pack('<' + format_code, value))

    def u8(self, value):
        self._pack('B', value, 1)

    def u32(self, value):
        self._pack('I', value, 4)

    def u16(self, value):
        self._pack('H', value, 2)

    def i32(self, value):
        self._pack('i', value, 4)

    def u64(self, value):
        self._pack('Q', value, 8)

    def i64(self, value):
        self._pack('q', value, 8)

    def f64(self, value):
        self._pack('d', value, 8)

    def f32(self, value):
        self._pack('f', value, 4)

    def boolean(self, value):
        self.u8(1 if value else 0)

    def string(self, value):
        encoded = value.encode('utf-8') + b'\x00'
        self.u32(len(encoded))
        self.data.extend(encoded)

    def octets(self, value):
        self.u32(len(value))
        self.data.extend(value)

    def time(self, stamp_ns):
        sec, nanosec = divmod(stamp_ns, 1_000_000_000)
        self.i32(sec)
        self.u32(nanosec)

    def header(self, stamp_ns, frame_id):
        self.time(stamp_ns)
        self.string(frame_id)

    def finish(self):
        return bytes(self.data)


def _image_blob(stamp_ns):
    writer = CdrWriter()
    writer.header(stamp_ns, 'camera_optical_frame')
    writer.u32(1)
    writer.u32(1)
    writer.string('mono8')
    writer.boolean(False)
    writer.u32(1)
    writer.octets(b'\x7f')
    return writer.finish()


def _point_cloud_blob(stamp_ns):
    writer = CdrWriter()
    writer.header(stamp_ns, 'lidar')
    writer.u32(1)
    writer.u32(1)
    writer.u32(2)
    writer.string('x')
    writer.u32(0)
    writer.u8(7)
    writer.u32(1)
    writer.string('timestamp')
    writer.u32(4)
    writer.u8(8)
    writer.u32(1)
    writer.boolean(False)
    writer.u32(12)
    writer.u32(12)
    writer.octets(struct.pack('<fd', 1.0, 100.0))
    writer.boolean(True)
    return writer.finish()


def _camera_info_blob(stamp_ns):
    writer = CdrWriter()
    writer.header(stamp_ns, 'camera_optical_frame')
    writer.u32(1)
    writer.u32(1)
    writer.string('')
    writer.u32(0)
    for _ in range(9 + 9 + 12):
        writer.f64(0.0)
    writer.u32(0)
    writer.u32(0)
    for _ in range(4):
        writer.u32(0)
    writer.boolean(False)
    return writer.finish()


def _trigger_blob(stamp_ns, index, schedule_slot=None,
                  missed_schedule_slots=0):
    if schedule_slot is None:
        schedule_slot = index + 1
    schedule_error_ns = 50_000
    scheduled_stamp_ns = stamp_ns - schedule_error_ns
    scheduled_monotonic_ns = (
        50_000_000_000 + (schedule_slot - 1) * PERIOD_NS)
    edge_monotonic_ns = scheduled_monotonic_ns + schedule_error_ns
    writer = CdrWriter()
    writer.header(stamp_ns, 'camera_do3')
    writer.string('session-1')
    writer.u64(index + 1)
    writer.u64(schedule_slot)
    writer.time(scheduled_stamp_ns)
    writer.u64(scheduled_monotonic_ns)
    writer.u64(edge_monotonic_ns)
    writer.i64(schedule_error_ns)
    writer.u64(30_000)
    writer.u64(30_000)
    writer.u32(1000)
    writer.u64(1_000_000)
    writer.string('gpiochip1')
    writer.u32(9)
    writer.u8(1)
    writer.u8(0)
    writer.u64(missed_schedule_slots)
    writer.boolean(True)
    writer.boolean(True)
    writer.boolean(False)
    return writer.finish()


def _association_blob(stamp_ns, index, receive_latency_ns=10_000_000,
                      status=0, matched=True, header_rewritten=True,
                      association_state=1, trigger_sequence=None,
                      camera_frame_id=None, recoverable_gap=False,
                      schedule_slot=None, unassociated_frame=False):
    if schedule_slot is None:
        schedule_slot = index + 1
    trigger_monotonic_ns = (
        50_000_000_000 + (schedule_slot - 1) * PERIOD_NS + 50_000)
    receive_monotonic_ns = trigger_monotonic_ns + receive_latency_ns
    writer = CdrWriter()
    writer.header(
        stamp_ns + receive_latency_ns if recoverable_gap else stamp_ns,
        'camera_optical_frame')
    if recoverable_gap:
        status = 2
        matched = False
        header_rewritten = False
        association_state = 3
        camera_frame_id = 0
    if unassociated_frame:
        status = 1
        matched = False
        header_rewritten = False
        association_state = 2
        trigger_sequence = 0
        trigger_monotonic_ns = 0
        receive_latency_ns = 0
        receive_monotonic_ns = (
            50_000_000_000 + (schedule_slot - 1) * PERIOD_NS + 12_000_000)
    writer.u8(status)
    writer.boolean(matched)
    writer.boolean(header_rewritten)
    writer.u8(association_state)
    writer.boolean(not unassociated_frame)
    writer.boolean(not unassociated_frame)
    writer.boolean(not unassociated_frame)
    writer.boolean(not recoverable_gap)
    writer.boolean(not recoverable_gap)
    writer.string('' if unassociated_frame else 'session-1')
    writer.u64(1)
    writer.u64(index + 1 if trigger_sequence is None else trigger_sequence)
    writer.u64(500 + index if camera_frame_id is None else camera_frame_id)
    writer.time(0 if unassociated_frame else stamp_ns)
    writer.time(stamp_ns if unassociated_frame
                else stamp_ns + receive_latency_ns)
    writer.u64(trigger_monotonic_ns)
    writer.u64(receive_monotonic_ns)
    writer.u64(receive_monotonic_ns + 1_000_000)
    writer.i64(receive_latency_ns)
    writer.u32(0)
    writer.string('matched' if status == 0 else 'negative association evidence')
    return writer.finish()


def _bool_blob(value=True):
    writer = CdrWriter()
    writer.boolean(value)
    return writer.finish()


def _diagnostics_blob():
    writer = CdrWriter()
    writer.header(BASE_STAMP_NS, '')
    writer.u32(4)
    for name in ('/ct020_gpio_trigger', '/ct020_camera_driver',
                 '/hi14_imu_driver', '/autohar_gnss_receiver'):
        writer.u8(0)
        writer.string(name)
        writer.string('OK')
        writer.string('ct020')
        writer.u32(1)
        writer.string('state')
        writer.string('ready')
    return writer.finish()


def _imu_blob(stamp_ns):
    writer = CdrWriter()
    writer.header(stamp_ns, 'imu_link')
    for value in (0.0, 0.0, 0.0, 1.0):
        writer.f64(value)
    for _ in range(9):
        writer.f64(0.01)
    for _ in range(3):
        writer.f64(0.0)
    for _ in range(9):
        writer.f64(0.01)
    for value in (0.0, 0.0, 9.81):
        writer.f64(value)
    for _ in range(9):
        writer.f64(0.01)
    return writer.finish()


def _gnss_raw_blob(stamp_ns, sequence):
    writer = CdrWriter()
    writer.header(stamp_ns, 'gnss_nav')
    writer.u64(sequence)
    writer.string('/dev/gnss_nav')
    writer.u32(460800)
    writer.u64(70_000_000_000 + sequence * 200_000_000)
    writer.octets(b'x' * 256)
    return writer.finish()


def _gnss_rmc_blob(stamp_ns, sequence):
    writer = CdrWriter()
    writer.header(stamp_ns, 'gnss_com2')
    writer.u64(sequence)
    writer.string('/dev/gnss_com2')
    writer.u32(115200)
    from datetime import datetime, timezone
    sample_utc = datetime.fromtimestamp(stamp_ns / 1_000_000_000, timezone.utc)
    # Build a synthetic test sentence with the same time as the test clock.
    body = ",".join(("GNRMC", sample_utc.strftime("%H%M%S") + ".00", "D",
                     "1200.0000", "N", "02400.0000", "E", "0.0", "0.0",
                     sample_utc.strftime("%d%m%y"), "0.0", "E", "R", "S"))
    checksum = 0
    for character in body:
        checksum ^= ord(character)
    writer.string(f"${body}*{checksum:02X}")
    writer.time(stamp_ns)
    writer.u64(80_000_000_000 + sequence * 1_000_000_000)
    writer.boolean(True)
    writer.string('D')
    writer.string('R')
    writer.f64(32.0)
    writer.f64(119.0)
    writer.f32(0.0)
    writer.f32(0.0)
    return writer.finish()


def _gnss_nav_blob(stamp_ns, sequence):
    writer = CdrWriter()
    writer.header(stamp_ns, 'gnss_dual_antenna')
    writer.u64(sequence)
    writer.string('/dev/gnss_nav')
    writer.u32(460800)
    packet = bytearray(124)
    packet[:6] = b'\xaa\x44\xbd\x6c\x75\x00'
    writer.octets(bytes(packet))
    writer.time(stamp_ns)
    writer.u64(70_000_000_000 + sequence * 200_000_000)
    writer.boolean(True)
    writer.u16(0x0075)
    writer.u16(2432)
    writer.u32(100_000 + sequence * 200)
    writer.f64((100_000 + sequence * 200) * 0.001)
    writer.u8(3)
    writer.u8(4)
    writer.string('narrow_int')
    for value in (20, 21, 22, 5):
        writer.u8(value)
    writer.f32(1.2)
    writer.f32(0.8)
    writer.f64(119.0)
    writer.f64(32.0)
    for value in (40.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.02,
                  0.01, 0.01, 0.02, 0.0, 0.0, 225.0):
        writer.f32(value)
    writer.u8(4)
    writer.string('dual_antenna')
    return writer.finish()


def _health_payload(frame_count):
    return {
        'schema_version': 6,
        'runtime_fault_policy': 'annotate_and_continue',
        'terminal': True,
        'clean_shutdown': True,
        'faults': [],
        'trigger_events': frame_count,
        'frame_associations': frame_count,
        'matched_frames': frame_count,
        'unassociated_camera_frames': 0,
        'recoverable_camera_gaps': 0,
        'recoverable_camera_schedule_gaps': 0,
        'recoverable_camera_total_gaps': 0,
        'recoverable_imu_gaps': 0,
        'recoverable_imu_missing_samples': 0,
        'recoverable_imu_maximum_source_gap_s': 0.0,
        'imu_bad_frame_policy': 'drop_crc_bad_frame_and_continue',
        'paired_trigger_association_evidence': frame_count,
        'pending_unpaired_trigger_events': 0,
        'pending_unpaired_associations': 0,
        'trigger_diagnostics': {'missed_schedule_slots': '0'},
        'camera_diagnostics': {
            'unmatched_frames': '0',
            'published_unassociated_pairs': '0',
        },
        'imu_diagnostics': {
            'serial_worker_alive': 'true',
            'crc_errors': '0',
            'crc_discard_policy': 'drop_bad_frame_continue',
            'device_time_gap_policy': 'record_forward_gap_continue',
            'serial_stale_basis': 'raw_serial_bytes',
        },
        'gnss_diagnostics': {'nav_worker_alive': 'true'},
        'aux_sensors_ready': True,
        'gnss_antenna_setup': 'dual_antenna',
        'gnss_nav_crc_policy': 'not_evaluated_by_operator_requirement',
    }


def _write_metadata_and_health(
        directory, counts, frame_count, database_name=None,
        faults=None):
    bag_info = {
        'storage_identifier': 'sqlite3',
        'duration': {'nanoseconds': max(frame_count, 1) * PERIOD_NS},
        'message_count': sum(counts.values()),
        'topics_with_message_count': [
            {
                'topic_metadata': {
                    'name': topic,
                    'type': EXPECTED_TOPIC_TYPES[topic],
                    'serialization_format': 'cdr',
                },
                'message_count': count,
            }
            for topic, count in counts.items()
        ],
    }
    if database_name is not None:
        bag_info['relative_file_paths'] = [database_name]
        bag_info['files'] = [{
            'path': database_name,
            'message_count': sum(counts.values()),
        }]
    metadata_path = directory / 'metadata.yaml'
    metadata_path.write_text(
        yaml.safe_dump({'rosbag2_bagfile_information': bag_info}),
        encoding='utf-8')
    health = _health_payload(frame_count)
    health['faults'] = faults or []
    health_path = directory / 'health.json'
    health_path.write_text(json.dumps(health), encoding='utf-8')
    return metadata_path, health_path


def _write_metadata_only(tmp_path, overrides=None, faults=None):
    counts = {topic: 100 for topic in REQUIRED_TOPICS}
    if overrides:
        counts.update(overrides)
    return _write_metadata_and_health(
        tmp_path, counts, 100, faults=faults)


def _write_bag(tmp_path, frame_count=3, camera_stamp_shift_ns=0,
               lidar_stamp_offsets=None, lidar_receive_offsets=None,
               camera_gap_indices=None, schedule_gap_before_indices=None,
               trigger_schedule_overrides=None, imu_gap_indices=None,
               imu_crc_errors=0, unassociated_after_indices=None):
    bag = tmp_path / 'bag'
    bag.mkdir()
    database = bag / 'bag_0.db3'
    schedule_gap_before_indices = set(schedule_gap_before_indices or [])
    trigger_schedule_overrides = trigger_schedule_overrides or {}
    if lidar_stamp_offsets is None:
        lidar_stamp_offsets = [index * PERIOD_NS for index in range(
            frame_count + len(schedule_gap_before_indices))]
    if lidar_receive_offsets is None:
        lidar_receive_offsets = [offset + 5_000_000
                                 for offset in lidar_stamp_offsets]
    if len(lidar_stamp_offsets) != len(lidar_receive_offsets):
        raise ValueError('LiDAR stamp/receive fixture lengths differ')
    camera_gap_indices = set(camera_gap_indices or [])
    unassociated_after_indices = set(unassociated_after_indices or [])
    imu_gap_indices = set(imu_gap_indices or [])

    messages = {
        topic: [] for topic in (
            REQUIRED_TOPICS + UNASSOCIATED_CAMERA_EVIDENCE_TOPICS)}
    messages['/camera/hardware_trigger_ready'].append(
        (BASE_STAMP_NS - 50_000_000, _bool_blob(True)))
    messages['/diagnostics'].append(
        (BASE_STAMP_NS - 40_000_000, _diagnostics_blob()))
    next_camera_frame_id = 500
    missed_schedule_slots = 0
    for index in range(frame_count):
        if index in schedule_gap_before_indices:
            missed_schedule_slots += 1
        schedule_slot = index + 1 + missed_schedule_slots
        event_schedule_slot, event_missed_schedule_slots = (
            trigger_schedule_overrides.get(
                index, (schedule_slot, missed_schedule_slots)))
        stamp_ns = (BASE_STAMP_NS
                    + (schedule_slot - 1) * PERIOD_NS
                    + camera_stamp_shift_ns)
        nominal_receive_ns = (
            BASE_STAMP_NS + (schedule_slot - 1) * PERIOD_NS)
        messages['/camera/trigger_event'].append(
            (nominal_receive_ns + 1_000_000,
             _trigger_blob(
                 stamp_ns, index,
                 schedule_slot=event_schedule_slot,
                 missed_schedule_slots=event_missed_schedule_slots)))
        is_gap = index in camera_gap_indices
        previous_gaps = [gap for gap in camera_gap_indices if gap < index]
        latest_gap = max(previous_gaps, default=None)
        in_resync = (
            latest_gap is not None and 0 < index - latest_gap <= 2)
        messages['/camera/frame_trigger_association'].append((
            nominal_receive_ns + 15_000_000,
            _association_blob(
                stamp_ns, index,
                association_state=3 if in_resync else 1,
                camera_frame_id=(0 if is_gap else next_camera_frame_id),
                recoverable_gap=is_gap,
                schedule_slot=schedule_slot)))
        if not is_gap:
            messages['/camera/image_raw'].append(
                (nominal_receive_ns + 20_000_000, _image_blob(stamp_ns)))
            messages['/camera/camera_info'].append(
                (nominal_receive_ns + 21_000_000,
                 _camera_info_blob(stamp_ns)))
            next_camera_frame_id += 1
        if index in unassociated_after_indices:
            orphan_stamp_ns = nominal_receive_ns + 12_000_000
            messages['/camera/frame_trigger_association'].append((
                nominal_receive_ns + 16_000_000,
                _association_blob(
                    orphan_stamp_ns, index,
                    camera_frame_id=next_camera_frame_id,
                    schedule_slot=schedule_slot,
                    unassociated_frame=True)))
            messages['/camera/unassociated_image_raw'].append((
                nominal_receive_ns + 22_000_000,
                _image_blob(orphan_stamp_ns)))
            messages['/camera/unassociated_camera_info'].append((
                nominal_receive_ns + 23_000_000,
                _camera_info_blob(orphan_stamp_ns)))
            next_camera_frame_id += 1
    for stamp_offset, receive_offset in zip(
            lidar_stamp_offsets, lidar_receive_offsets):
        messages['/iv_points'].append((
            BASE_STAMP_NS + receive_offset,
            _point_cloud_blob(BASE_STAMP_NS + stamp_offset)))

    camera_span_ns = max(
        frame_count + len(schedule_gap_before_indices) - 1, 1) * PERIOD_NS
    imu_count = max(20, camera_span_ns // 2_000_000 + 5)
    for index in range(int(imu_count)):
        if index in imu_gap_indices:
            continue
        stamp_ns = BASE_STAMP_NS - 2_000_000 + index * 2_000_000
        messages['/imu/data'].append(
            (stamp_ns + 500_000, _imu_blob(stamp_ns)))
    nav_count = max(10, camera_span_ns // 200_000_000 + 2)
    for index in range(int(nav_count)):
        stamp_ns = BASE_STAMP_NS - 200_000_000 + index * 200_000_000
        sequence = index + 1
        messages['/gnss/nav'].append(
            (stamp_ns + 5_000_000, _gnss_nav_blob(stamp_ns, sequence)))
        messages['/gnss/nav/raw'].append(
            (stamp_ns + 4_000_000, _gnss_raw_blob(stamp_ns, sequence)))
    rmc_count = max(5, camera_span_ns // 1_000_000_000 + 2)
    for index in range(int(rmc_count)):
        stamp_ns = BASE_STAMP_NS - 1_000_000_000 + index * 1_000_000_000
        messages['/gnss/rmc'].append(
            (stamp_ns + 5_000_000, _gnss_rmc_blob(stamp_ns, index + 1)))

    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            'CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, '
            'type TEXT, serialization_format TEXT, '
            'offered_qos_profiles TEXT)')
        connection.execute(
            'CREATE TABLE messages(id INTEGER PRIMARY KEY, '
            'topic_id INTEGER, timestamp INTEGER, data BLOB)')
        row_id = 1
        for topic_id, topic in enumerate(messages, 1):
            connection.execute(
                'INSERT INTO topics VALUES(?,?,?,?,?)',
                (topic_id, topic, EXPECTED_TOPIC_TYPES[topic], 'cdr', ''))
            for receive_stamp_ns, blob in messages[topic]:
                connection.execute(
                    'INSERT INTO messages VALUES(?,?,?,?)',
                    (row_id, topic_id, receive_stamp_ns, blob))
                row_id += 1

    counts = {topic: len(topic_messages)
              for topic, topic_messages in messages.items()}
    metadata, health = _write_metadata_and_health(
        bag, counts, frame_count, database.name)
    lidar_gap_count = validate_capture.lidar_gap_budget_summary(
        [BASE_STAMP_NS + offset for offset in lidar_stamp_offsets],
        10.0)['count']
    schedule_gap_count = len(schedule_gap_before_indices)
    if (camera_gap_indices or schedule_gap_count or lidar_gap_count
            or unassociated_after_indices
            or imu_gap_indices or imu_crc_errors):
        payload = json.loads(health.read_text(encoding='utf-8'))
        payload['matched_frames'] = frame_count - len(camera_gap_indices)
        payload['frame_associations'] = (
            frame_count + len(unassociated_after_indices))
        payload['unassociated_camera_frames'] = len(
            unassociated_after_indices)
        payload['recoverable_camera_gaps'] = len(camera_gap_indices)
        payload['recoverable_camera_schedule_gaps'] = schedule_gap_count
        payload['recoverable_camera_total_gaps'] = (
            len(camera_gap_indices) + schedule_gap_count
            + len(unassociated_after_indices))
        payload['camera_diagnostics']['unmatched_frames'] = str(
            len(unassociated_after_indices))
        payload['camera_diagnostics'][
            'published_unassociated_pairs'] = str(
                len(unassociated_after_indices))
        payload['trigger_diagnostics']['missed_schedule_slots'] = str(
            schedule_gap_count)
        payload['recoverable_lidar_gaps'] = lidar_gap_count
        payload['recoverable_imu_gaps'] = len(imu_gap_indices)
        payload['recoverable_imu_missing_samples'] = len(imu_gap_indices)
        payload['recoverable_imu_maximum_source_gap_s'] = (
            0.004 if imu_gap_indices else 0.0)
        payload['imu_diagnostics']['crc_errors'] = str(imu_crc_errors)
        payload['quality_state'] = 'VALIDATED_WITH_GAPS'
        health.write_text(json.dumps(payload), encoding='utf-8')
    return metadata, health, bag, database


def _validate_compact(metadata, health, bag, **kwargs):
    return validate(
        metadata, health, bag_uri=bag, min_capture_duration_s=0.2,
        **kwargs)


def test_bag_uri_is_required(tmp_path):
    metadata, health = _write_metadata_only(tmp_path)
    report = validate(metadata, health)
    assert report['valid'] is False
    assert any('bag URI is required' in item for item in report['errors'])


def test_imu_gap_summary_marks_missing_samples_without_invalidating():
    stamps = [1_000_000_000, 1_002_000_000,
              1_019_995_000, 1_021_995_000]

    quality = validate_capture.imu_gap_quality_summary(stamps)

    assert quality['count'] == 1
    assert quality['estimated_missing_samples'] == 8
    assert quality['maximum_source_gap_s'] == pytest.approx(0.017995)
    assert quality['policy'] == 'record_forward_gap_continue'


def test_imu_crc_drop_and_forward_gap_keep_complete_capture(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=20, imu_gap_indices={100},
        imu_crc_errors=1)

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True, report['errors']
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['imu_gap_quality']['count'] == 1
    assert report['imu_gap_quality']['estimated_missing_samples'] == 1
    assert report['sensor_quality']['imu']['crc_errors'] == 1
    assert any('CRC-bad frame' in item for item in report['warnings'])


def test_camera_evidence_count_mismatch_is_invalid(tmp_path):
    metadata, health = _write_metadata_only(
        tmp_path, {'/camera/image_raw': 99})
    report = validate(metadata, health)
    assert report['valid'] is False
    assert any('Image/CameraInfo counts differ' in item
               for item in report['errors'])


def test_one_explicit_camera_gap_is_validated_with_gaps(tmp_path):
    metadata, health, bag, unused_database = _write_bag(
        tmp_path, frame_count=6, camera_gap_indices={2})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['camera_gap_quality']['count'] == 1
    assert report['camera_gap_quality']['sequences'] == [3]
    assert report['camera_gap_quality'][
        'excluded_from_clean_groups'] == [3, 4, 5]
    assert report['camera_trigger_mapping'][
        '/camera/image_raw']['missing_count'] == 0


def test_one_authenticated_schedule_gap_keeps_all_real_groups(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=8, schedule_gap_before_indices={5})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True, report['errors']
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    quality = report['camera_gap_quality']
    assert quality['count'] == 1
    assert quality['association_count'] == 0
    assert quality['schedule_count'] == 1
    assert quality['schedule_slots'] == [6]
    assert quality['identity_errors'] == []
    assert report['camera_trigger_mapping'][
        '/camera/image_raw']['expected_count'] == 8
    assert report['camera_trigger_mapping'][
        '/camera/image_raw']['observed_count'] == 8
    assert report['camera_trigger_mapping'][
        '/camera/image_raw']['missing_count'] == 0
    assert report['camera_trigger_mapping'][
        '/camera/image_raw']['extra_count'] == 0


def test_repeated_cumulative_schedule_gap_is_not_recounted():
    records = [
        {
            'session_id': 'session-1',
            'sequence': sequence,
            'schedule_slot': slot,
            'missed_schedule_slots': missed,
            'header_stamp_ns': BASE_STAMP_NS + (slot - 1) * PERIOD_NS,
        }
        for sequence, slot, missed in (
            (1, 1, 0), (2, 3, 1), (3, 4, 1), (4, 5, 1))
    ]

    quality = validate_capture.camera_gap_budget_summary(records, [])

    assert quality['within_budget'] is True
    assert quality['schedule_count'] == 1
    assert quality['schedule_slots'] == [2]


def test_large_schedule_gap_keeps_compact_evidence():
    records = [
        {
            'session_id': 'session-1',
            'sequence': 1,
            'schedule_slot': 1,
            'missed_schedule_slots': 0,
            'header_stamp_ns': BASE_STAMP_NS,
        },
        {
            'session_id': 'session-1',
            'sequence': 2,
            'schedule_slot': 10_000_002,
            'missed_schedule_slots': 10_000_000,
            'header_stamp_ns': BASE_STAMP_NS + PERIOD_NS,
        },
    ]

    quality = validate_capture.camera_gap_budget_summary(records, [])

    assert quality['within_budget'] is True
    assert quality['schedule_count'] == 10_000_000
    assert quality['maximum_consecutive'] == 10_000_000
    assert quality['maximum_in_60s'] == 10_000_000
    assert len(quality['schedule_slots']) == validate_capture.GAP_EVIDENCE_LIMIT
    assert quality['schedule_slots_truncated'] == (
        10_000_000 - validate_capture.GAP_EVIDENCE_LIMIT)


def test_inconsistent_schedule_slot_counter_is_invalid(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=6,
        trigger_schedule_overrides={3: (5, 0)})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is False
    assert report['camera_gap_quality']['identity_errors']
    assert any('camera schedule/association identity evidence is inconsistent'
               in item
               for item in report['errors'])


def test_three_schedule_gaps_in_window_are_annotated(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=8, schedule_gap_before_indices={2, 4, 6})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['camera_gap_quality']['schedule_count'] == 3
    assert report['camera_gap_quality']['maximum_in_60s'] == 3
    assert any('camera gaps were explicitly excluded' in item
               for item in report['warnings'])


def test_schedule_and_association_gaps_are_annotated_together(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=8,
        schedule_gap_before_indices={2}, camera_gap_indices={4, 6})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['camera_gap_quality']['schedule_count'] == 1
    assert report['camera_gap_quality']['association_count'] == 2
    assert report['camera_gap_quality']['count'] == 3
    assert any('camera gaps were explicitly excluded' in item
               for item in report['warnings'])


def test_unassociated_frame_is_preserved_outside_synchronized_topics(
        tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=6, camera_gap_indices={2},
        unassociated_after_indices={2})

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['camera_evidence_counts']['/camera/image_raw'] == 5
    assert report['unassociated_camera_evidence_counts'] == {
        '/camera/unassociated_image_raw': 1,
        '/camera/unassociated_camera_info': 1,
    }
    for mapping in report['camera_unassociated_mapping'].values():
        assert mapping['expected_count'] == 1
        assert mapping['observed_count'] == 1
        assert mapping['missing_count'] == 0
        assert mapping['extra_count'] == 0
        assert mapping['duplicate_count'] == 0
    assert any('preserved outside clean synchronized topics' in item
               for item in report['warnings'])


def test_missing_unassociated_camera_info_is_invalid(tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=6, camera_gap_indices={2},
        unassociated_after_indices={2})
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/unassociated_camera_info',)).fetchone()[0]
        connection.execute(
            'DELETE FROM messages WHERE topic_id=?', (topic_id,))

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is False
    assert any('unassociated-association receive stamp mapping mismatch'
               in item for item in report['errors'])


def test_guard_fault_is_invalid(tmp_path):
    metadata, health = _write_metadata_only(
        tmp_path, faults=['CLOCK_REALTIME step'])
    report = validate(metadata, health)
    assert report['valid'] is False
    assert any('live guard fault' in item for item in report['errors'])


def test_supervisor_runtime_annotation_marks_valid_capture_with_gaps(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    annotations = tmp_path / 'runtime_annotations.log'
    annotations.write_text(
        '2026-08-23T01:00:00.000000000Z BEGIN key=time_sync '
        'detail=sample stale\n'
        '2026-08-23T01:00:02.000000000Z RECOVERED key=time_sync '
        'detail=healthy\n', encoding='utf-8')

    report = _validate_compact(
        metadata, health, bag, runtime_annotations_path=annotations)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['supervisor_runtime_annotations']['count'] == 2
    assert any('supervisor recorded 2 runtime anomaly transitions' in item
               for item in report['warnings'])


def test_supervisor_runtime_annotation_report_is_bounded(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    annotations = tmp_path / 'runtime_annotations.log'
    annotations.write_text(
        ''.join('annotation-%d\n' % index for index in range(300)),
        encoding='utf-8')

    report = _validate_compact(
        metadata, health, bag, runtime_annotations_path=annotations)

    evidence = report['supervisor_runtime_annotations']
    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert evidence['count'] == 300
    assert len(evidence['records']) == 256
    assert evidence['records_truncated'] == 44


def test_bag_and_guard_count_mismatch_is_invalid(tmp_path):
    metadata, health = _write_metadata_only(
        tmp_path, {'/camera/trigger_event': 99})
    report = validate(metadata, health)
    assert report['valid'] is False
    assert any('bag/guard count mismatch' in item
               for item in report['errors'])


def test_nonterminal_guard_is_invalid(tmp_path):
    metadata, health = _write_metadata_only(tmp_path)
    payload = json.loads(health.read_text(encoding='utf-8'))
    payload['terminal'] = False
    health.write_text(json.dumps(payload), encoding='utf-8')
    report = validate(metadata, health)
    assert report['valid'] is False
    assert any('not terminal' in item for item in report['errors'])


def test_complete_sqlite_fixture_is_valid(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is True, report['errors']
    assert report['sqlite_topic_counts'] == report['topic_counts']
    inspection = report['database_inspection']
    assert inspection['complete'] is True
    assert inspection['inventory_complete'] is True
    assert inspection['record_scan_complete'] is True
    assert inspection['fatal_error'] is None
    assert inspection['record_error_count'] == 0
    assert inspection['record_errors'] == []
    assert inspection['failed_topic_counts'] == {}
    assert inspection['parsed_topic_counts'] == {
        topic: report['topic_counts'][topic]
        for topic in (
            REQUIRED_TOPICS + UNASSOCIATED_CAMERA_EVIDENCE_TOPICS)}
    assert report['database_files'][0]['message_count'] == report[
        'total_messages']


def test_zero_camera_frames_fail_without_validator_internal_error(tmp_path):
    lidar_offsets = [index * PERIOD_NS for index in range(5)]
    metadata, health, bag, unused_database = _write_bag(
        tmp_path, frame_count=0, lidar_stamp_offsets=lidar_offsets)

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is False
    assert report['quality_state'] == 'INVALID'
    assert report['database_inspection']['fatal_error'] is None
    assert report['camera_activity_duration_s'] is None
    assert report['camera_maximum_trigger_gap_s'] is None
    assert report['camera_minimum_trigger_gap_s'] is None
    assert any('required topic has no messages: /camera/trigger_event'
               in item for item in report['errors'])
    assert 'capture contains multiple trigger sessions' not in report['errors']
    assert 'capture contains multiple acquisition epochs' not in report['errors']
    assert not any('bag database/timestamp validation failed' in item
                   for item in report['errors'])
    json.dumps(report, allow_nan=False)


def test_ten_second_capture_passes_default_minimum(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path, frame_count=100)
    report = validate(metadata, health, bag_uri=bag)
    assert report['valid'] is True, report['errors']
    assert report['camera_activity_duration_s'] == 10.0


def test_compensated_per_topic_count_corruption_is_invalid(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path)
    with closing(sqlite3.connect(database)) as connection, connection:
        image_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/image_raw',)).fetchone()[0]
        diagnostics_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/diagnostics',)).fetchone()[0]
        connection.execute(
            'DELETE FROM messages WHERE id=(SELECT MAX(id) FROM messages '
            'WHERE topic_id=?)', (image_id,))
        new_id = connection.execute(
            'SELECT MAX(id)+1 FROM messages').fetchone()[0]
        connection.execute(
            'INSERT INTO messages VALUES(?,?,?,?)',
            (new_id, diagnostics_id, BASE_STAMP_NS,
             _diagnostics_blob()))
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('topic count mismatch' in item for item in report['errors'])


def test_truncated_cdr_is_invalid(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/image_raw',)).fetchone()[0]
        row_id, blob = connection.execute(
            'SELECT id, data FROM messages WHERE topic_id=? LIMIT 1',
            (topic_id,)).fetchone()
        connection.execute(
            'UPDATE messages SET data=? WHERE id=?', (blob[:-1], row_id))
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('bag record validation failed for 1 message' in item
               for item in report['errors'])
    inspection = report['database_inspection']
    assert inspection['complete'] is False
    assert inspection['inventory_complete'] is True
    assert inspection['record_scan_complete'] is True
    assert inspection['fatal_error'] is None
    assert inspection['record_error_count'] == 1
    assert inspection['failed_topic_counts'] == {'/camera/image_raw': 1}
    assert inspection['parsed_topic_counts']['/camera/image_raw'] == 2
    record_error = inspection['record_errors'][0]
    assert record_error['relative_path'] == 'bag_0.db3'
    assert record_error['topic'] == '/camera/image_raw'
    assert record_error['mode'] == 'sparse_cdr'
    assert record_error['recorder_timestamp_ns'] == (
        BASE_STAMP_NS + 20_000_000)
    assert record_error['message']
    assert report['sqlite_topic_counts'] == report['topic_counts']
    assert report['database_files'][0]['message_count'] == report[
        'total_messages']
    assert report['database_receive_bounds_ns'][0] is not None
    assert report['lidar_stamp_rate_hz'] == pytest.approx(10.0)
    assert report['camera_trigger_stamp_rate_hz'] == pytest.approx(10.0)
    assert report['camera_activity_duration_s'] == pytest.approx(0.3)


def test_multiple_association_record_errors_do_not_short_circuit(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path, frame_count=4)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        rows = list(connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id',
            (topic_id,)))
        for index, (row_id,) in enumerate(rows[:2]):
            stamp_ns = BASE_STAMP_NS + index * PERIOD_NS
            connection.execute(
                'UPDATE messages SET data=? WHERE id=?',
                (_association_blob(
                    stamp_ns, index, status=2, matched=False,
                    header_rewritten=False, camera_frame_id=0),
                 row_id))

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is False
    inspection = report['database_inspection']
    assert inspection['record_error_count'] == 2
    assert inspection['failed_topic_counts'] == {
        '/camera/frame_trigger_association': 2}
    assert inspection['parsed_topic_counts'][
        '/camera/frame_trigger_association'] == 2
    assert [item['details']['trigger_sequence']
            for item in inspection['record_errors']] == [1, 2]
    assert [item['details']['camera_frame_id']
            for item in inspection['record_errors']] == [0, 0]
    assert report['sqlite_topic_counts'] == report['topic_counts']
    assert report['database_files'][0]['message_count'] == report[
        'total_messages']
    for topic in ('/camera/image_raw', '/camera/camera_info'):
        mapping = report['camera_trigger_mapping'][topic]
        assert mapping['missing_count'] == 0
        assert mapping['extra_count'] == 0
        assert mapping['duplicate_count'] == 0
    assert report['camera_trigger_stamp_rate_hz'] == pytest.approx(10.0)
    assert report['camera_activity_duration_s'] == pytest.approx(0.4)
    assert report['association_timing']['complete'] is False
    assert report['association_timing']['parsed_count'] == 2
    assert report['association_timing']['sqlite_count'] == 4


def test_record_error_details_are_bounded_but_total_is_preserved(
        tmp_path, monkeypatch):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=4)
    monkeypatch.setattr(validate_capture, 'MAX_RECORDED_RECORD_ERRORS', 2)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        rows = list(connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id',
            (topic_id,)))
        for index, (row_id,) in enumerate(rows):
            stamp_ns = BASE_STAMP_NS + index * PERIOD_NS
            connection.execute(
                'UPDATE messages SET data=? WHERE id=?',
                (_association_blob(
                    stamp_ns, index, status=2, matched=False,
                    header_rewritten=False, camera_frame_id=0),
                 row_id))

    report = _validate_compact(metadata, health, bag)
    inspection = report['database_inspection']

    assert report['valid'] is False
    assert inspection['record_error_count'] == 4
    assert len(inspection['record_errors']) == 2
    assert inspection['record_error_detail_limit'] == 2
    assert inspection['record_error_details_truncated'] is True
    assert inspection['failed_topic_counts'] == {
        '/camera/frame_trigger_association': 4}


def test_fatal_database_inspection_uses_null_not_fake_zero(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    document = yaml.safe_load(metadata.read_text(encoding='utf-8'))
    info = document['rosbag2_bagfile_information']
    info['relative_file_paths'] = ['missing.db3']
    for entry in info.get('files', []):
        entry['path'] = 'missing.db3'
    metadata.write_text(yaml.safe_dump(document), encoding='utf-8')

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is False
    inspection = report['database_inspection']
    assert inspection['complete'] is False
    assert inspection['inventory_complete'] is False
    assert inspection['record_scan_complete'] is False
    assert 'database is missing' in inspection['fatal_error']
    assert inspection['parsed_topic_counts'] is None
    assert inspection['failed_topic_counts'] is None
    for key in (
            'database_files', 'sqlite_topic_counts',
            'database_receive_bounds_ns', 'lidar_stamp_rate_hz',
            'lidar_maximum_stamp_gap_s', 'camera_trigger_stamp_rate_hz',
            'camera_maximum_trigger_gap_s', 'camera_minimum_trigger_gap_s',
            'camera_activity_duration_s',
            'maximum_header_recorder_delta_s', 'camera_trigger_mapping',
            'association_timing', 'lidar_camera_recorder_coverage'):
        assert report[key] is None, key


def test_one_second_camera_epoch_shift_is_invalid(tmp_path):
    metadata, health, bag, _ = _write_bag(
        tmp_path, camera_stamp_shift_ns=1_000_000_000)
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('recorder timestamp precedes source header' in item
               for item in report['errors'])


def test_noncanonical_cdr_bool_is_invalid(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/hardware_trigger_ready',)).fetchone()[0]
        connection.execute(
            'UPDATE messages SET data=? WHERE topic_id=?',
            (b'\x00\x01\x00\x00\x02', topic_id))
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('boolean value 2' in item for item in report['errors'])


def test_lidar_requires_float64_timestamp_field(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/iv_points',)).fetchone()[0]
        row_id, blob = connection.execute(
            'SELECT id, data FROM messages WHERE topic_id=? LIMIT 1',
            (topic_id,)).fetchone()
        corrupted = blob.replace(b'timestamp\x00', b'bad_stamp\x00', 1)
        assert len(corrupted) == len(blob)
        connection.execute(
            'UPDATE messages SET data=? WHERE id=?', (corrupted, row_id))
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('timestamp FLOAT64[1]' in item for item in report['errors'])


def test_one_lidar_frame_gap_is_validated_with_gaps(tmp_path):
    offsets = [0, 100_000_000, 200_000_000, 300_000_000,
               400_000_000, 600_000_000, 700_000_000, 800_000_000,
               900_000_000, 1_000_000_000, 1_100_000_000]
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=len(offsets), lidar_stamp_offsets=offsets)
    report = _validate_compact(
        metadata, health, bag, lidar_max_gap_s=0.25)
    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['effective_lidar_maximum_gap_limit_s'] == 0.18
    assert report['lidar_gap_quality']['count'] == 1


def test_three_consecutive_lidar_gaps_are_annotated(tmp_path):
    offsets = [0, 100_000_000, 200_000_000, 600_000_000,
               700_000_000, 800_000_000]
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=len(offsets), lidar_stamp_offsets=offsets)

    report = _validate_compact(metadata, health, bag)

    assert report['valid'] is True
    assert report['quality_state'] == 'VALIDATED_WITH_GAPS'
    assert report['lidar_gap_quality']['maximum_consecutive'] == 3
    assert any('LiDAR missing frames were explicitly recorded' in item
               for item in report['warnings'])


def test_large_lidar_gap_keeps_compact_evidence():
    quality = validate_capture.lidar_gap_budget_summary(
        [BASE_STAMP_NS, BASE_STAMP_NS + 1_000_000_000_000], 10.0)

    assert quality['within_budget'] is True
    assert quality['count'] == 9_999
    assert quality['maximum_consecutive'] == 9_999
    assert quality['maximum_in_60s'] == 9_999
    assert quality['gap_intervals'] == 1
    assert len(quality['gaps']) == 1
    assert quality['gaps'][0]['missing_count'] == 9_999


def test_default_minimum_capture_duration_is_enforced(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    report = validate(metadata, health, bag_uri=bag)
    assert report['valid'] is False
    assert any('camera active duration' in item
               for item in report['errors'])


def test_lidar_recorder_coverage_is_required(tmp_path):
    frame_count = 10
    stamp_offsets = [index * PERIOD_NS for index in range(frame_count)]
    receive_offsets = [min(offset + 5_000_000, 500_000_000)
                       for offset in stamp_offsets]
    metadata, health, bag, _ = _write_bag(
        tmp_path, frame_count=frame_count,
        lidar_stamp_offsets=stamp_offsets,
        lidar_receive_offsets=receive_offsets)
    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert any('coverage ends too early' in item
               for item in report['errors'])


def test_camera_stamp_mapping_reports_missing_extra_and_duplicate(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path, frame_count=4)
    extra_stamp_ns = BASE_STAMP_NS + 25_000_000
    duplicate_stamp_ns = BASE_STAMP_NS + PERIOD_NS
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/image_raw',)).fetchone()[0]
        rows = list(connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY timestamp, id',
            (topic_id,)))
        connection.execute(
            'UPDATE messages SET data=? WHERE id=?',
            (_image_blob(extra_stamp_ns), rows[0][0]))
        connection.execute(
            'UPDATE messages SET data=? WHERE id=?',
            (_image_blob(duplicate_stamp_ns), rows[3][0]))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    mapping = report['camera_trigger_mapping']['/camera/image_raw']
    assert mapping['missing_count'] == 2
    assert mapping['extra_count'] == 1
    assert mapping['duplicate_count'] == 1
    missing_sequences = sorted(
        reference['sequence']
        for item in mapping['missing']
        for reference in item['trigger_sequences'])
    assert missing_sequences == [1, 4]
    assert mapping['extra'] == [{
        'stamp_ns': extra_stamp_ns,
        'count': 1,
    }]
    assert mapping['duplicates'] == [{
        'stamp_ns': duplicate_stamp_ns,
        'duplicate_count': 1,
        'observed_count': 2,
        'expected_count': 1,
        'trigger_sequences': [{
            'session_id': 'session-1',
            'sequence': 2,
        }],
    }]
    mapping_errors = [
        item for item in report['errors']
        if '/camera/image_raw TriggerEvent stamp mapping mismatch' in item
    ]
    assert len(mapping_errors) == 1
    assert 'trigger_sequences=1,4' in mapping_errors[0]
    assert report['camera_trigger_mapping'][
        '/camera/camera_info']['missing_count'] == 0


def test_camera_source_checks_ignore_recorder_order(tmp_path):
    metadata, health, bag, database = _write_bag(tmp_path)
    reordered_topics = (
        '/camera/trigger_event',
        '/camera/frame_trigger_association',
        '/camera/image_raw',
        '/camera/camera_info',
    )
    with closing(sqlite3.connect(database)) as connection, connection:
        for topic in reordered_topics:
            topic_id = connection.execute(
                'SELECT id FROM topics WHERE name=?', (topic,)).fetchone()[0]
            rows = list(connection.execute(
                'SELECT id, timestamp FROM messages WHERE topic_id=? '
                'ORDER BY timestamp, id', (topic_id,)))
            first_id, first_timestamp = rows[0]
            last_id, last_timestamp = rows[-1]
            connection.execute(
                'UPDATE messages SET timestamp=? WHERE id=?',
                (last_timestamp, first_id))
            connection.execute(
                'UPDATE messages SET timestamp=? WHERE id=?',
                (first_timestamp, last_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is True, report['errors']
    assert all(
        mapping['missing_count'] == 0
        and mapping['extra_count'] == 0
        and mapping['duplicate_count'] == 0
        for mapping in report['camera_trigger_mapping'].values())


def test_association_recorder_ingest_backlog_is_aggregated_warning(
        tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=10)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        rows = list(connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id',
            (topic_id,)))
        for index, (row_id,) in enumerate(rows[:3]):
            receive_stamp_ns = (
                BASE_STAMP_NS + index * PERIOD_NS + 10_000_000)
            connection.execute(
                'UPDATE messages SET timestamp=? WHERE id=?',
                (receive_stamp_ns + 500_000_001, row_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is True, report['errors']
    timing = report['association_timing'][
        'receive_to_recorder_ingest']
    assert timing['threshold_ns'] == 500_000_000
    assert timing['over_limit_count'] == 3
    assert [item['sequence'] for item in timing['over_limit']] == [1, 2, 3]
    assert not any('receive->recorder ingest' in item
                   for item in report['errors'])
    assert len(report['warnings']) == 1
    assert 'camera recorder delivery backlog' in report['warnings'][0]
    delivery = report['delivery_latency']
    assert delivery['positive_over_limit_count'] == 3
    assert delivery['negative_over_limit_count'] == 0
    assert [item['sequence'] for item in delivery['outliers']] == [1, 2, 3]
    assert all(item['relative_path'] == 'bag_0.db3'
               for item in delivery['outliers'])
    assert all(item['nearest_database_boundary_delta_ns'] is not None
               for item in delivery['outliers'])


def test_association_recorder_timestamp_before_source_is_hard_failure(
        tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=10)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        row_id = connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id LIMIT 1',
            (topic_id,)).fetchone()[0]
        receive_stamp_ns = BASE_STAMP_NS + 10_000_000
        connection.execute(
            'UPDATE messages SET timestamp=? WHERE id=?',
            (receive_stamp_ns - 500_000_001, row_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    assert report['delivery_latency']['negative_over_limit_count'] == 1
    assert any('recorder timestamp before source receive' in item
               for item in report['errors'])


def test_image_recorder_backlog_preserves_complete_mapping_and_warns(
        tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=10)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/image_raw',)).fetchone()[0]
        rows = list(connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id LIMIT 2',
            (topic_id,)))
        for index, (row_id,) in enumerate(rows):
            header_stamp_ns = BASE_STAMP_NS + index * PERIOD_NS
            connection.execute(
                'UPDATE messages SET timestamp=? WHERE id=?',
                (header_stamp_ns + 700_000_000, row_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is True, report['errors']
    mapping = report['camera_trigger_mapping']['/camera/image_raw']
    assert mapping['missing_count'] == 0
    assert mapping['extra_count'] == 0
    assert mapping['duplicate_count'] == 0
    delivery = report['delivery_latency']
    image_outliers = [item for item in delivery['outliers']
                      if item['topic'] == '/camera/image_raw']
    assert len(image_outliers) == 2
    assert [item['trigger_sequences'] for item in image_outliers] == [[1], [2]]


def test_association_recorder_ingest_exact_limit_passes(tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=10)
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        row_id = connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id LIMIT 1',
            (topic_id,)).fetchone()[0]
        receive_stamp_ns = BASE_STAMP_NS + 10_000_000
        connection.execute(
            'UPDATE messages SET timestamp=? WHERE id=?',
            (receive_stamp_ns + 500_000_000, row_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is True, report['errors']
    timing = report['association_timing'][
        'receive_to_recorder_ingest']
    assert timing['maximum_absolute_delta_ns'] == 500_000_000
    assert timing['over_limit_count'] == 0


def test_association_source_and_recorder_latency_are_separate(tmp_path):
    metadata, health, bag, database = _write_bag(
        tmp_path, frame_count=10)
    source_latency_ns = 500_000_001
    recorder_ingest_ns = 15_000_000
    with closing(sqlite3.connect(database)) as connection, connection:
        topic_id = connection.execute(
            'SELECT id FROM topics WHERE name=?',
            ('/camera/frame_trigger_association',)).fetchone()[0]
        row_id = connection.execute(
            'SELECT id FROM messages WHERE topic_id=? ORDER BY id LIMIT 1',
            (topic_id,)).fetchone()[0]
        connection.execute(
            'UPDATE messages SET timestamp=?, data=? WHERE id=?',
            (BASE_STAMP_NS + source_latency_ns + recorder_ingest_ns,
             _association_blob(
                 BASE_STAMP_NS, 0,
                 receive_latency_ns=source_latency_ns),
             row_id))

    report = _validate_compact(metadata, health, bag)
    assert report['valid'] is False
    source = report['association_timing']['source_header_to_receive']
    ingest = report['association_timing']['receive_to_recorder_ingest']
    assert source['over_limit_count'] == 1
    assert source['over_limit'][0]['sequence'] == 1
    assert ingest['over_limit_count'] == 0
    source_errors = [
        item for item in report['errors']
        if 'association source header->receive exceeds' in item
    ]
    ingest_errors = [
        item for item in report['errors']
        if 'association receive->recorder ingest exceeds' in item
    ]
    assert len(source_errors) == 1
    assert not ingest_errors


def test_guard_marks_unclean_before_ros_teardown():
    guard_path = (
        WORKSPACE / 'src' / 'autohar_capture_guard' /
        'autohar_capture_guard' / 'capture_guard.py')
    source = guard_path.read_text(encoding='utf-8')
    provisional = source.index('node.clean_shutdown = False')
    first_write = source.index('node._write_status()', provisional)
    destroy = source.index('node.destroy_node()', first_write)
    shutdown = source.index('rclpy.try_shutdown()', destroy)
    final_clean = source.index(
        'node.clean_shutdown = bool(clean_candidate and not node.faults)',
        shutdown)
    final_write = source.index('node._write_status()', final_clean)
    assert provisional < first_write < destroy < shutdown < final_clean
    assert final_clean < final_write


def _write_phc_health(tmp_path, statuses):
    path = tmp_path / 'phc_health.log'
    path.write_text('\n'.join(
        '2026-08-07T00:00:00Z status=%s samples=60 servo_states=s2:60 '
        'fatal_events=0' % status for status in statuses) + '\n',
        encoding='utf-8')
    return path


def test_degraded_phc_health_is_valid_with_warning(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    phc_health = _write_phc_health(
        tmp_path, ['GREEN', 'DEGRADED', 'GREEN'])
    report = _validate_compact(
        metadata, health, bag, phc_health_path=phc_health)
    assert report['valid'] is True, report['errors']
    assert report['phc_health']['worst_status'] == 'DEGRADED'
    assert any('DEGRADED' in item for item in report['warnings'])


def test_failed_phc_health_invalidates_bag(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    phc_health = _write_phc_health(tmp_path, ['GREEN', 'FAIL'])
    report = _validate_compact(
        metadata, health, bag, phc_health_path=phc_health)
    assert report['valid'] is False
    assert any('PHC health log contains a FAIL' in item
               for item in report['errors'])


def test_missing_phc_health_log_invalidates_production_check(tmp_path):
    metadata, health, bag, _ = _write_bag(tmp_path)
    report = _validate_compact(
        metadata, health, bag,
        phc_health_path=tmp_path / 'missing_phc_health.log')
    assert report['valid'] is False
    assert any('PHC health log validation failed' in item
               for item in report['errors'])


def test_phc_journal_probe_does_not_depend_on_sudo_cache():
    script_path = Path(__file__).with_name('sync_capture.sh')
    source = script_path.read_text(encoding='utf-8')
    start = source.index('recent_phc_health_report()')
    end = source.index('\n}\n', start)
    probe = source[start:end]
    assert 'journalctl -b -u phc2sys' in probe
    assert 'sudo -n' not in probe


def test_formal_capture_pins_async_camera_and_bounded_recorder_cache():
    script_path = Path(__file__).with_name('sync_capture.sh')
    source = script_path.read_text(encoding='utf-8')
    assert 'RMW_IMPLEMENTATION=${CAMERA_RMW_IMPLEMENTATION}' in source
    assert ('RMW_FASTRTPS_PUBLICATION_MODE='
            '${CAMERA_RMW_PUBLICATION_MODE}') in source
    assert '--max-cache-size "${ROSBAG_MAX_CACHE_SIZE_BYTES}"' in source
    assert 'wait_for_camera_publish_drain' in source
    assert 'sleep "${CAMERA_DDS_RECORDER_SETTLE_S}"' in source
