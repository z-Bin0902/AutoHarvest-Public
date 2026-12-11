#!/usr/bin/env python3
"""Validate rosbag2 files, timestamp evidence, and live-health summary."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys

import yaml


REQUIRED_TOPICS = (
    '/iv_points',
    '/camera/image_raw',
    '/camera/camera_info',
    '/camera/trigger_event',
    '/camera/frame_trigger_association',
    '/camera/hardware_trigger_ready',
    '/imu/data',
    '/gnss/rmc',
    '/gnss/nav',
    '/gnss/nav/raw',
    '/diagnostics',
)

CAMERA_EVIDENCE_TOPICS = (
    '/camera/image_raw',
    '/camera/camera_info',
    '/camera/trigger_event',
    '/camera/frame_trigger_association',
)
UNASSOCIATED_CAMERA_EVIDENCE_TOPICS = (
    '/camera/unassociated_image_raw',
    '/camera/unassociated_camera_info',
)
ALL_CAMERA_EVIDENCE_TOPICS = (
    CAMERA_EVIDENCE_TOPICS + UNASSOCIATED_CAMERA_EVIDENCE_TOPICS)

EXPECTED_TOPIC_TYPES = {
    '/iv_points': 'sensor_msgs/msg/PointCloud2',
    '/camera/image_raw': 'sensor_msgs/msg/Image',
    '/camera/camera_info': 'sensor_msgs/msg/CameraInfo',
    '/camera/unassociated_image_raw': 'sensor_msgs/msg/Image',
    '/camera/unassociated_camera_info': 'sensor_msgs/msg/CameraInfo',
    '/camera/trigger_event': (
        'hikrobot_ct020_interfaces/msg/TriggerEvent'),
    '/camera/frame_trigger_association': (
        'hikrobot_ct020_interfaces/msg/FrameTriggerAssociation'),
    '/camera/hardware_trigger_ready': 'std_msgs/msg/Bool',
    '/imu/data': 'sensor_msgs/msg/Imu',
    '/gnss/rmc': 'autohar_data_capture_interfaces/msg/GnssRmc',
    '/gnss/nav': 'autohar_data_capture_interfaces/msg/GnssNav',
    '/gnss/nav/raw': 'autohar_data_capture_interfaces/msg/GnssRaw',
    '/diagnostics': 'diagnostic_msgs/msg/DiagnosticArray',
}

MAX_HEADER_RECEIVE_DELTA_NS = 500_000_000
MAX_ASSOCIATION_SOURCE_DELTA_NS = 500_000_000
MAX_ASSOCIATION_RECORDER_INGEST_NS = 500_000_000
LIDAR_CAMERA_COVERAGE_TOLERANCE_NS = 200_000_000
IMU_COVERAGE_TOLERANCE_NS = 20_000_000
GNSS_NAV_COVERAGE_TOLERANCE_NS = 400_000_000
GNSS_RMC_COVERAGE_TOLERANCE_NS = 1_500_000_000
GNSS_EPOCH_ALIGNMENT_LIMIT_NS = 2_000_000_000
MAX_GNSS_SOURCE_RECEIVE_DELTA_NS = 2_000_000_000
HARD_LIDAR_MAX_GAP_S = 0.18
IMU_GAP_MARK_THRESHOLD_S = 0.003
IMU_EXPECTED_PERIOD_NS = 2_000_000
IMU_GAP_DETAIL_LIMIT = 100
ASSOCIATION_STATUS_MATCHED = 0
ASSOCIATION_STATUS_FRAME_WITHOUT_TRIGGER = 1
ASSOCIATION_STATUS_TRIGGER_TIMEOUT = 2
ASSOCIATION_STATE_LOCKED = 1
ASSOCIATION_STATE_DESYNC = 2
ASSOCIATION_STATE_RESYNC = 3
GAP_MAX_CONSECUTIVE = 2
GAP_MAX_PER_WINDOW = 2
GAP_WINDOW_NS = 60_000_000_000
GAP_RATIO_DENOMINATOR = 2000
GAP_EVIDENCE_LIMIT = 256
MIN_RATE_SAMPLE_COUNT = 20
HEAVY_PAYLOAD_PREFIX_BYTES = {
    '/camera/image_raw': 4096,
    '/camera/unassociated_image_raw': 4096,
    '/iv_points': 65_536,
}
HEAVY_PAYLOAD_TAIL_BYTES = 16
MAX_RECORDED_RECORD_ERRORS = 1000
MAX_RECORDED_DELIVERY_OUTLIERS = 1000


class RecordValidationError(ValueError):
    """A decodable ROS record that violates the capture evidence contract."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = dict(details or {})

POINT_FIELD_SIZES = {
    1: 1,  # INT8
    2: 1,  # UINT8
    3: 2,  # INT16
    4: 2,  # UINT16
    5: 4,  # INT32
    6: 4,  # UINT32
    7: 4,  # FLOAT32
    8: 8,  # FLOAT64
}


def load_bag_information(metadata_path):
    with Path(metadata_path).open('r', encoding='utf-8') as stream:
        document = yaml.safe_load(stream)
    info = document.get('rosbag2_bagfile_information', document)
    counts = {}
    for entry in info.get('topics_with_message_count', []):
        metadata = entry.get('topic_metadata', {})
        name = metadata.get('name')
        if name:
            counts[name] = counts.get(name, 0) + int(
                entry.get('message_count', 0))
    duration = info.get('duration', {})
    duration_ns = int(duration.get('nanoseconds', 0))
    return info, counts, duration_ns, int(info.get('message_count', 0))


def relative_database_paths(info):
    paths = list(info.get('relative_file_paths', []))
    file_entries = info.get('files', [])
    listed = [entry.get('path') for entry in file_entries
              if entry.get('path')]
    if paths and listed and Counter(paths) != Counter(listed):
        raise ValueError(
            'metadata relative_file_paths and files[].path disagree')
    selected = paths or listed
    if len(selected) != len(set(selected)):
        raise ValueError('metadata database file list contains duplicates')
    return selected


def metadata_topic_types(info):
    result = {}
    for entry in info.get('topics_with_message_count', []):
        metadata = entry.get('topic_metadata', {})
        name = metadata.get('name')
        topic_type = metadata.get('type')
        if name and topic_type:
            result[name] = topic_type
    return result


def metadata_serialization_formats(info):
    result = {}
    for entry in info.get('topics_with_message_count', []):
        metadata = entry.get('topic_metadata', {})
        name = metadata.get('name')
        serialization_format = metadata.get('serialization_format')
        if name and serialization_format:
            result[name] = serialization_format
    return result


def metadata_file_counts(info):
    return {
        entry.get('path'): int(entry['message_count'])
        for entry in info.get('files', [])
        if entry.get('path') and 'message_count' in entry
    }


class CdrReader:
    """Small bounded CDR1 reader for the exact ROS messages in this bag."""

    def __init__(self, blob):
        self.data = memoryview(blob)
        if len(self.data) < 4:
            raise ValueError('serialized message has no CDR encapsulation')
        representation = bytes(self.data[:2])
        if representation == b'\x00\x01':
            self.endian = '<'
        elif representation == b'\x00\x00':
            self.endian = '>'
        else:
            raise ValueError(
                'unsupported CDR encapsulation %r' % representation)
        self.offset = 4

    def _align(self, alignment):
        padding = (-(self.offset - 4)) % alignment
        self._require(padding)
        self.offset += padding

    def _require(self, size):
        if size < 0 or self.offset + size > len(self.data):
            raise ValueError('serialized message is truncated at byte %d' %
                             self.offset)

    def _unpack(self, format_code, size, alignment):
        self._align(alignment)
        self._require(size)
        value = struct.unpack_from(
            self.endian + format_code, self.data, self.offset)[0]
        self.offset += size
        return value

    def u8(self):
        return self._unpack('B', 1, 1)

    def u32(self):
        return self._unpack('I', 4, 4)

    def u16(self):
        return self._unpack('H', 2, 2)

    def i32(self):
        return self._unpack('i', 4, 4)

    def u64(self):
        return self._unpack('Q', 8, 8)

    def i64(self):
        return self._unpack('q', 8, 8)

    def f64(self):
        return self._unpack('d', 8, 8)

    def f32(self):
        return self._unpack('f', 4, 4)

    def boolean(self):
        value = self.u8()
        if value not in (0, 1):
            raise ValueError('invalid CDR boolean value %d' % value)
        return value == 1

    def string(self, maximum=1_048_576):
        length = self.u32()
        if length < 1 or length > maximum:
            raise ValueError('invalid CDR string length %d' % length)
        self._require(length)
        raw = bytes(self.data[self.offset:self.offset + length])
        self.offset += length
        if raw[-1:] != b'\x00':
            raise ValueError('CDR string is not NUL terminated')
        try:
            return raw[:-1].decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError('CDR string is not UTF-8: %s' % exc) from exc

    def octet_length(self, maximum=1_073_741_824):
        length = self.u32()
        if length > maximum:
            raise ValueError('invalid CDR octet sequence length %d' % length)
        return length

    def octets(self, maximum=1_073_741_824):
        length = self.octet_length(maximum)
        self._require(length)
        self.offset += length
        return length

    def octet_bytes(self, maximum=1_073_741_824):
        length = self.octet_length(maximum)
        self._require(length)
        value = bytes(self.data[self.offset:self.offset + length])
        self.offset += length
        return value

    def finish(self):
        remaining = bytes(self.data[self.offset:])
        if remaining and (len(remaining) > 7 or any(remaining)):
            raise ValueError(
                'serialized message has %d unexpected trailing bytes' %
                len(remaining))
        self.offset = len(self.data)


def _time_ns(reader):
    sec = reader.i32()
    nanosec = reader.u32()
    if nanosec >= 1_000_000_000:
        raise ValueError('invalid ROS time %d.%09d' % (sec, nanosec))
    return sec * 1_000_000_000 + nanosec


def _header(reader, require_positive=True):
    stamp_ns = _time_ns(reader)
    frame_id = reader.string()
    if require_positive and stamp_ns <= 0:
        raise ValueError('ROS header stamp must be positive')
    return stamp_ns, frame_id


def _read_image_layout(reader):
    stamp_ns, frame_id = _header(reader)
    height = reader.u32()
    width = reader.u32()
    encoding = reader.string(256)
    reader.boolean()
    step = reader.u32()
    data_length = reader.octet_length()
    data_offset = reader.offset
    if not frame_id or not height or not width or not encoding or not step:
        raise ValueError('Image contains an empty required field')
    if data_length != height * step:
        raise ValueError(
            'Image data length %d differs from height*step %d' %
            (data_length, height * step))
    return stamp_ns, data_offset, data_length


def _parse_image(reader):
    stamp_ns, _, data_length = _read_image_layout(reader)
    reader._require(data_length)
    reader.offset += data_length
    reader.finish()
    return {'header_stamp_ns': stamp_ns}


def _read_point_cloud_layout(reader):
    stamp_ns, frame_id = _header(reader)
    height = reader.u32()
    width = reader.u32()
    field_count = reader.u32()
    if field_count > 4096:
        raise ValueError('PointCloud2 field count is unreasonable')
    fields = []
    for _ in range(field_count):
        fields.append((
            reader.string(1024), reader.u32(), reader.u8(), reader.u32()))
    reader.boolean()
    point_step = reader.u32()
    row_step = reader.u32()
    data_length = reader.octet_length()
    data_offset = reader.offset
    if not frame_id or not height or not width or not fields or not point_step:
        raise ValueError('PointCloud2 contains an empty required field')
    if row_step < width * point_step:
        raise ValueError('PointCloud2 row_step is smaller than one row')
    if data_length != height * row_step:
        raise ValueError('PointCloud2 data length does not match dimensions')
    for name, offset, datatype, count in fields:
        size = POINT_FIELD_SIZES.get(datatype)
        if not name or size is None or not count:
            raise ValueError('PointCloud2 contains an invalid PointField')
        if offset + size * count > point_step:
            raise ValueError('PointCloud2 PointField exceeds point_step')
    timestamp_fields = [field for field in fields if field[0] == 'timestamp']
    if (len(timestamp_fields) != 1
            or timestamp_fields[0][2] != 8
            or timestamp_fields[0][3] != 1):
        raise ValueError(
            'PointCloud2 requires one timestamp FLOAT64[1] field')
    return stamp_ns, data_offset, data_length


def _parse_point_cloud(reader):
    stamp_ns, _, data_length = _read_point_cloud_layout(reader)
    reader._require(data_length)
    reader.offset += data_length
    reader.boolean()
    reader.finish()
    return {'header_stamp_ns': stamp_ns}


def _validate_serialized_extent(total_length, expected_length, tail):
    trailing = total_length - expected_length
    if trailing < 0:
        raise ValueError(
            'serialized payload is %d bytes shorter than declared' %
            (-trailing))
    if trailing > 7:
        raise ValueError(
            'serialized message has %d unexpected trailing bytes' % trailing)
    if trailing:
        if len(tail) < trailing or any(bytes(tail[-trailing:])):
            raise ValueError('serialized message has nonzero trailing bytes')


def _parse_sparse_image(prefix, total_length, tail):
    reader = CdrReader(prefix)
    stamp_ns, data_offset, data_length = _read_image_layout(reader)
    _validate_serialized_extent(
        total_length, data_offset + data_length, tail)
    return {'header_stamp_ns': stamp_ns}


def _parse_sparse_point_cloud(prefix, total_length, tail):
    reader = CdrReader(prefix)
    stamp_ns, data_offset, data_length = _read_point_cloud_layout(reader)
    dense_offset = data_offset + data_length
    _validate_serialized_extent(total_length, dense_offset + 1, tail)
    tail_start = total_length - len(tail)
    dense_index = dense_offset - tail_start
    if dense_index < 0 or dense_index >= len(tail):
        raise ValueError('PointCloud2 is_dense byte is unavailable')
    dense_value = tail[dense_index]
    if dense_value not in (0, 1):
        raise ValueError(
            'invalid PointCloud2 is_dense boolean value %d' % dense_value)
    return {'header_stamp_ns': stamp_ns}


def _parse_camera_info(reader):
    stamp_ns, frame_id = _header(reader)
    height = reader.u32()
    width = reader.u32()
    reader.string(1024)
    distortion_count = reader.u32()
    if distortion_count > 4096:
        raise ValueError('CameraInfo distortion vector is unreasonable')
    for _ in range(distortion_count):
        reader.f64()
    for _ in range(9 + 9 + 12):
        reader.f64()
    reader.u32()
    reader.u32()
    for _ in range(4):
        reader.u32()
    reader.boolean()
    reader.finish()
    if not frame_id or not height or not width:
        raise ValueError('CameraInfo contains an empty required field')
    return {'header_stamp_ns': stamp_ns}


def _parse_trigger_event(reader):
    header_stamp_ns, frame_id = _header(reader)
    session_id = reader.string(4096)
    sequence = reader.u64()
    schedule_slot = reader.u64()
    scheduled_stamp_ns = _time_ns(reader)
    scheduled_monotonic_ns = reader.u64()
    edge_monotonic_ns = reader.u64()
    schedule_error_ns = reader.i64()
    set_call_duration_ns = reader.u64()
    uncertainty_ns = reader.u64()
    pulse_width_us = reader.u32()
    observed_pulse_width_ns = reader.u64()
    gpio_chip = reader.string(4096)
    gpio_line = reader.u32()
    active_value = reader.u8()
    idle_value = reader.u8()
    missed_schedule_slots = reader.u64()
    release_succeeded = reader.boolean()
    line_low_confirmed = reader.boolean()
    realtime_step_detected = reader.boolean()
    reader.finish()
    if not frame_id or not session_id or not sequence or not schedule_slot:
        raise ValueError('TriggerEvent identity is empty/zero')
    if scheduled_stamp_ns <= 0 or scheduled_monotonic_ns <= 0:
        raise ValueError('TriggerEvent scheduled time is invalid')
    if edge_monotonic_ns - scheduled_monotonic_ns != schedule_error_ns:
        raise ValueError('TriggerEvent monotonic schedule identity failed')
    if header_stamp_ns - scheduled_stamp_ns != schedule_error_ns:
        raise ValueError('TriggerEvent realtime schedule identity failed')
    if set_call_duration_ns != uncertainty_ns:
        raise ValueError('TriggerEvent uncertainty identity failed')
    if not pulse_width_us or not observed_pulse_width_ns:
        raise ValueError('TriggerEvent pulse width is zero')
    if (gpio_chip != 'gpiochip1' or gpio_line != 9
            or active_value != 1 or idle_value != 0):
        raise ValueError(
            'TriggerEvent is not the approved DO3 gpiochip1 line 9')
    if not release_succeeded or not line_low_confirmed:
        raise ValueError('TriggerEvent did not safely return DO3 idle')
    if realtime_step_detected:
        raise ValueError('TriggerEvent detected a CLOCK_REALTIME step')
    return {
        'header_stamp_ns': header_stamp_ns,
        'session_id': session_id,
        'sequence': sequence,
        'schedule_slot': schedule_slot,
        'missed_schedule_slots': missed_schedule_slots,
        'trigger_monotonic_ns': edge_monotonic_ns,
    }


def _parse_association(reader):
    header_stamp_ns, frame_id = _header(reader)
    status = reader.u8()
    matched = reader.boolean()
    header_rewritten = reader.boolean()
    association_state = reader.u8()
    source_valid = reader.boolean()
    trigger_time_valid = reader.boolean()
    trigger_release_succeeded = reader.boolean()
    frame_id_valid = reader.boolean()
    frame_id_contiguous = reader.boolean()
    session_id = reader.string(4096)
    acquisition_epoch = reader.u64()
    trigger_sequence = reader.u64()
    camera_frame_id = reader.u64()
    trigger_stamp_ns = _time_ns(reader)
    receive_stamp_ns = _time_ns(reader)
    trigger_monotonic_ns = reader.u64()
    receive_monotonic_ns = reader.u64()
    decision_monotonic_ns = reader.u64()
    receive_latency_ns = reader.i64()
    buffer_status = reader.u32()
    detail = reader.string(65_536)
    reader.finish()
    matched_flags = (
        matched and header_rewritten and source_valid
        and trigger_time_valid and trigger_release_succeeded
        and frame_id_valid and frame_id_contiguous)
    valid_match = (
        status == ASSOCIATION_STATUS_MATCHED
        and association_state in (
            ASSOCIATION_STATE_LOCKED, ASSOCIATION_STATE_RESYNC)
        and matched_flags)
    recoverable_gap = (
        status == ASSOCIATION_STATUS_TRIGGER_TIMEOUT
        and association_state == ASSOCIATION_STATE_RESYNC
        and not matched and not header_rewritten
        and source_valid and trigger_time_valid
        and trigger_release_succeeded
        and not frame_id_valid and not frame_id_contiguous
        and trigger_sequence > 0 and camera_frame_id == 0)
    unassociated_frame = (
        status == ASSOCIATION_STATUS_FRAME_WITHOUT_TRIGGER
        and association_state == ASSOCIATION_STATE_DESYNC
        and not matched and not header_rewritten
        and not source_valid and not trigger_time_valid
        and not trigger_release_succeeded
        and frame_id_valid and frame_id_contiguous
        and not session_id and trigger_sequence == 0
        and camera_frame_id > 0
        and trigger_stamp_ns == 0 and trigger_monotonic_ns == 0
        and header_stamp_ns == receive_stamp_ns
        and receive_stamp_ns > 0 and receive_monotonic_ns > 0
        and receive_monotonic_ns <= decision_monotonic_ns
        and receive_latency_ns == 0 and buffer_status == 0)
    if not valid_match and not recoverable_gap and not unassociated_frame:
        details = {
            'status': status,
            'matched': matched,
            'header_rewritten': header_rewritten,
            'association_state': association_state,
            'trigger_sequence': trigger_sequence,
            'camera_frame_id': camera_frame_id,
        }
        raise RecordValidationError(
            'FrameTriggerAssociation is neither a valid match, a recoverable '
            'camera gap, nor a strictly identified unassociated frame: '
            'status=%d matched=%s rewrite=%s state=%d sequence=%d frame=%d'
            % (status, matched, header_rewritten, association_state,
               trigger_sequence, camera_frame_id),
            details)
    if not frame_id or not acquisition_epoch or not detail:
        raise ValueError('FrameTriggerAssociation identity is empty/zero')
    if (not unassociated_frame
            and (not session_id or not trigger_sequence)):
        raise ValueError('FrameTriggerAssociation trigger identity is empty')
    if not unassociated_frame and trigger_stamp_ns <= 0:
        raise ValueError('FrameTriggerAssociation trigger stamp is invalid')
    if valid_match and header_stamp_ns != trigger_stamp_ns:
        raise ValueError('FrameTriggerAssociation trigger stamp mismatch')
    if not unassociated_frame and receive_stamp_ns < trigger_stamp_ns:
        raise ValueError('FrameTriggerAssociation receive precedes trigger')
    if unassociated_frame:
        if not (0 < receive_monotonic_ns <= decision_monotonic_ns):
            raise ValueError(
                'unassociated FrameTriggerAssociation monotonic order is invalid')
    else:
        if not (0 < trigger_monotonic_ns <= receive_monotonic_ns
                <= decision_monotonic_ns):
            raise ValueError(
                'FrameTriggerAssociation monotonic order is invalid')
        if (receive_monotonic_ns - trigger_monotonic_ns
                != receive_latency_ns):
            raise ValueError(
                'FrameTriggerAssociation latency identity failed')
    if ((valid_match or unassociated_frame)
            and (not camera_frame_id or buffer_status != 0)):
        raise ValueError(
            'FrameTriggerAssociation buffer status is not success')
    return {
        'header_stamp_ns': header_stamp_ns,
        'trigger_stamp_ns': trigger_stamp_ns,
        'session_id': session_id,
        'sequence': trigger_sequence,
        'acquisition_epoch': acquisition_epoch,
        'camera_frame_id': camera_frame_id,
        'trigger_monotonic_ns': trigger_monotonic_ns,
        'receive_stamp_ns': receive_stamp_ns,
        'receive_monotonic_ns': receive_monotonic_ns,
        'status': status,
        'matched': matched,
        'association_state': association_state,
        'recoverable_gap': recoverable_gap,
        'unassociated_frame': unassociated_frame,
    }


def _parse_bool(reader):
    value = reader.boolean()
    reader.finish()
    return {'value': value}


def _require_finite(values, label):
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError('%s contains a non-finite value' % label)


def _parse_imu(reader):
    stamp_ns, frame_id = _header(reader)
    orientation = [reader.f64() for _ in range(4)]
    orientation_covariance = [reader.f64() for _ in range(9)]
    angular_velocity = [reader.f64() for _ in range(3)]
    angular_velocity_covariance = [reader.f64() for _ in range(9)]
    linear_acceleration = [reader.f64() for _ in range(3)]
    linear_acceleration_covariance = [reader.f64() for _ in range(9)]
    reader.finish()
    _require_finite(
        orientation + orientation_covariance + angular_velocity
        + angular_velocity_covariance + linear_acceleration
        + linear_acceleration_covariance,
        'IMU message')
    return {
        'header_stamp_ns': stamp_ns,
        'frame_id': frame_id,
    }


def _parse_gnss_raw(reader):
    stamp_ns, frame_id = _header(reader)
    sequence = reader.u64()
    source_device = reader.string(1024)
    baud = reader.u32()
    receive_monotonic_ns = reader.u64()
    data_length = reader.octets(1_048_576)
    reader.finish()
    if sequence <= 0 or receive_monotonic_ns <= 0 or data_length <= 0:
        raise ValueError('GNSS raw sequence/clock/data is invalid')
    return {
        'header_stamp_ns': stamp_ns,
        'frame_id': frame_id,
        'sequence': sequence,
        'source_device': source_device,
        'baud': baud,
        'receive_monotonic_ns': receive_monotonic_ns,
        'data_length': data_length,
    }


def _parse_gnss_rmc(reader):
    stamp_ns, frame_id = _header(reader)
    sequence = reader.u64()
    source_device = reader.string(1024)
    baud = reader.u32()
    raw_sentence = reader.string(4096)
    receive_realtime_ns = _time_ns(reader)
    receive_monotonic_ns = reader.u64()
    source_time_valid = reader.boolean()
    solution_status = reader.string(128)
    mode = reader.string(128)
    latitude_deg = reader.f64()
    longitude_deg = reader.f64()
    speed_mps = reader.f32()
    track_deg = reader.f32()
    reader.finish()
    _require_finite(
        (latitude_deg, longitude_deg, speed_mps, track_deg),
        'GNSS RMC message')
    return {
        'header_stamp_ns': stamp_ns,
        'frame_id': frame_id,
        'sequence': sequence,
        'source_device': source_device,
        'baud': baud,
        'raw_sentence': raw_sentence,
        'receive_realtime_ns': receive_realtime_ns,
        'receive_monotonic_ns': receive_monotonic_ns,
        'source_time_valid': source_time_valid,
        'solution_status': solution_status,
        'mode': mode,
        'latitude_deg': latitude_deg,
        'longitude_deg': longitude_deg,
    }


def _parse_gnss_nav(reader):
    stamp_ns, frame_id = _header(reader)
    sequence = reader.u64()
    source_device = reader.string(1024)
    baud = reader.u32()
    raw_packet = reader.octet_bytes(4096)
    receive_realtime_ns = _time_ns(reader)
    receive_monotonic_ns = reader.u64()
    source_time_valid = reader.boolean()
    message_id = reader.u16()
    gps_week = reader.u16()
    gps_week_time_raw = reader.u32()
    gps_sow_s = reader.f64()
    time_flags = reader.u8()
    position_type = reader.u8()
    position_name = reader.string(128)
    satellites_used = reader.u8()
    satellites_tracked = reader.u8()
    satellites_observed = reader.u8()
    position_frequency_hz = reader.u8()
    pdop = reader.f32()
    hdop = reader.f32()
    longitude_deg = reader.f64()
    latitude_deg = reader.f64()
    floats = [reader.f32() for _ in range(13)]
    heading_flag_raw = reader.u8()
    antenna_setup = reader.string(128)
    reader.finish()
    _require_finite(
        [gps_sow_s, pdop, hdop, longitude_deg, latitude_deg] + floats,
        'GNSS NAV message')
    return {
        'header_stamp_ns': stamp_ns,
        'frame_id': frame_id,
        'sequence': sequence,
        'source_device': source_device,
        'baud': baud,
        'raw_packet': raw_packet,
        'receive_realtime_ns': receive_realtime_ns,
        'receive_monotonic_ns': receive_monotonic_ns,
        'source_time_valid': source_time_valid,
        'message_id': message_id,
        'gps_week': gps_week,
        'gps_week_time_raw': gps_week_time_raw,
        'gps_sow_s': gps_sow_s,
        'time_flags': time_flags,
        'position_type': position_type,
        'position_name': position_name,
        'satellites_used': satellites_used,
        'satellites_tracked': satellites_tracked,
        'satellites_observed': satellites_observed,
        'position_frequency_hz': position_frequency_hz,
        'pdop': pdop,
        'hdop': hdop,
        'longitude_deg': longitude_deg,
        'latitude_deg': latitude_deg,
        'ellipsoid_height_m': floats[0],
        'ground_speed_mps': floats[11],
        'heading_deg': floats[12],
        'heading_flag_raw': heading_flag_raw,
        'antenna_setup': antenna_setup,
    }


def _parse_diagnostics(reader):
    stamp_ns, _ = _header(reader, require_positive=False)
    status_count = reader.u32()
    if status_count > 100_000:
        raise ValueError('DiagnosticArray status count is unreasonable')
    names = []
    maximum_level = 0
    for _ in range(status_count):
        level = reader.u8()
        if level > 3:
            raise ValueError('DiagnosticStatus level is invalid')
        maximum_level = max(maximum_level, level)
        names.append(reader.string(65_536))
        reader.string(1_048_576)
        reader.string(65_536)
        value_count = reader.u32()
        if value_count > 100_000:
            raise ValueError('DiagnosticStatus value count is unreasonable')
        for _ in range(value_count):
            reader.string(65_536)
            reader.string(1_048_576)
    reader.finish()
    return {
        'header_stamp_ns': stamp_ns,
        'diagnostic_names': names,
        'maximum_level': maximum_level,
    }


PARSERS = {
    '/iv_points': _parse_point_cloud,
    '/camera/image_raw': _parse_image,
    '/camera/unassociated_image_raw': _parse_image,
    '/camera/camera_info': _parse_camera_info,
    '/camera/unassociated_camera_info': _parse_camera_info,
    '/camera/trigger_event': _parse_trigger_event,
    '/camera/frame_trigger_association': _parse_association,
    '/camera/hardware_trigger_ready': _parse_bool,
    '/imu/data': _parse_imu,
    '/gnss/rmc': _parse_gnss_rmc,
    '/gnss/nav': _parse_gnss_nav,
    '/gnss/nav/raw': _parse_gnss_raw,
    '/diagnostics': _parse_diagnostics,
}


def parse_cdr_message(topic, blob):
    parser = PARSERS.get(topic)
    if parser is None:
        raise ValueError('no CDR parser for selected topic %s' % topic)
    return parser(CdrReader(blob))


def parse_sparse_cdr_message(topic, prefix, total_length, tail):
    if topic in ('/camera/image_raw', '/camera/unassociated_image_raw'):
        return _parse_sparse_image(prefix, total_length, tail)
    if topic == '/iv_points':
        return _parse_sparse_point_cloud(prefix, total_length, tail)
    raise ValueError('topic %s does not support sparse CDR parsing' % topic)


def inspect_databases(bag_dir, relative_paths, wanted_topics):
    bag_dir = Path(bag_dir).resolve()
    records = {topic: [] for topic in wanted_topics}
    actual_counts = Counter()
    failed_topic_counts = Counter()
    record_errors = []
    record_error_count = 0
    total_rows = 0
    database_files = []
    receive_bounds = [None, None]
    for relative in relative_paths:
        database = (bag_dir / relative).resolve()
        if bag_dir != database.parent and bag_dir not in database.parents:
            raise ValueError('bag database escapes bag directory: %s' %
                             relative)
        if not database.is_file():
            raise ValueError('bag database is missing: %s' % database)
        if database.stat().st_size <= 0:
            raise ValueError('bag database is empty: %s' % database)
        uri = 'file:%s?mode=ro' % database.as_posix()
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            quick_check = [row[0] for row in connection.execute(
                'PRAGMA quick_check')]
            if quick_check != ['ok']:
                raise ValueError('sqlite quick_check failed for %s: %s' %
                                 (database, quick_check))
            table_names = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not {'topics', 'messages'}.issubset(table_names):
                raise ValueError('invalid rosbag sqlite schema: %s' %
                                 database)
            topic_rows = list(connection.execute(
                'SELECT id, name, type, serialization_format FROM topics'))
            names = [row[1] for row in topic_rows]
            if len(names) != len(set(names)):
                raise ValueError('sqlite contains duplicate topic names')
            topics = {name: (topic_id, topic_type, serialization_format)
                      for topic_id, name, topic_type, serialization_format
                      in topic_rows}
            for topic in wanted_topics:
                if topic not in topics:
                    continue
                _, topic_type, serialization_format = topics[topic]
                expected_type = EXPECTED_TOPIC_TYPES.get(topic)
                if expected_type and topic_type != expected_type:
                    raise ValueError(
                        'sqlite topic type mismatch for %s: %s' %
                        (topic, topic_type))
                if serialization_format != 'cdr':
                    raise ValueError(
                        'sqlite serialization format for %s is %s' %
                        (topic, serialization_format))

            rows = int(connection.execute(
                'SELECT COUNT(*) FROM messages').fetchone()[0])
            grouped = {
                name: int(count) for name, count in connection.execute(
                    'SELECT t.name, COUNT(*) FROM messages m '
                    'JOIN topics t ON t.id=m.topic_id GROUP BY t.name')
            }
            if sum(grouped.values()) != rows:
                raise ValueError('sqlite contains messages with unknown topic')
            actual_counts.update(grouped)
            total_rows += rows
            database_files.append({
                'relative_path': relative,
                'path': str(database),
                'size_bytes': database.stat().st_size,
                'message_count': rows,
                'topic_counts': grouped,
                'first_recorder_timestamp_ns': None,
                'last_recorder_timestamp_ns': None,
            })
            bounds = connection.execute(
                'SELECT MIN(timestamp), MAX(timestamp) FROM messages'
            ).fetchone()
            database_files[-1]['first_recorder_timestamp_ns'] = (
                None if bounds[0] is None else int(bounds[0]))
            database_files[-1]['last_recorder_timestamp_ns'] = (
                None if bounds[1] is None else int(bounds[1]))
            for index, value in enumerate(bounds):
                if value is None:
                    continue
                if (receive_bounds[index] is None
                        or (index == 0 and value < receive_bounds[index])
                        or (index == 1 and value > receive_bounds[index])):
                    receive_bounds[index] = int(value)

            small_topics = sorted(
                set(wanted_topics) - set(HEAVY_PAYLOAD_PREFIX_BYTES))
            if small_topics:
                placeholders = ','.join('?' for _ in small_topics)
                query = (
                    'SELECT t.name, m.timestamp, m.data FROM messages m '
                    'JOIN topics t ON t.id=m.topic_id '
                    'WHERE t.name IN (%s) ORDER BY m.timestamp, m.id' %
                    placeholders)
                for topic, receive_timestamp_ns, blob in connection.execute(
                        query, tuple(small_topics)):
                    try:
                        record = parse_cdr_message(topic, blob)
                    except Exception as exc:
                        record_error_count += 1
                        failed_topic_counts[topic] += 1
                        error = {
                            'relative_path': relative,
                            'topic': topic,
                            'recorder_timestamp_ns': int(
                                receive_timestamp_ns),
                            'mode': 'full_cdr',
                            'message': str(exc),
                        }
                        details = getattr(exc, 'details', None)
                        if details:
                            error['details'] = details
                        if len(record_errors) < MAX_RECORDED_RECORD_ERRORS:
                            record_errors.append(error)
                        continue
                    record['receive_timestamp_ns'] = int(receive_timestamp_ns)
                    record['relative_path'] = relative
                    records[topic].append(record)

            for topic in sorted(
                    set(wanted_topics) & set(HEAVY_PAYLOAD_PREFIX_BYTES)):
                topic_record = topics.get(topic)
                if topic_record is None:
                    continue
                topic_id = topic_record[0]
                prefix_bytes = HEAVY_PAYLOAD_PREFIX_BYTES[topic]
                query = (
                    'SELECT timestamp, length(data), '
                    'substr(data, 1, ?), substr(data, -1 * ?) '
                    'FROM messages WHERE topic_id=? '
                    'ORDER BY timestamp, id')
                parameters = (
                    prefix_bytes, HEAVY_PAYLOAD_TAIL_BYTES, topic_id)
                for (receive_timestamp_ns, total_length, prefix,
                     tail) in connection.execute(query, parameters):
                    try:
                        record = parse_sparse_cdr_message(
                            topic, prefix, int(total_length), tail)
                    except Exception as exc:
                        record_error_count += 1
                        failed_topic_counts[topic] += 1
                        error = {
                            'relative_path': relative,
                            'topic': topic,
                            'recorder_timestamp_ns': int(
                                receive_timestamp_ns),
                            'mode': 'sparse_cdr',
                            'message': str(exc),
                        }
                        details = getattr(exc, 'details', None)
                        if details:
                            error['details'] = details
                        if len(record_errors) < MAX_RECORDED_RECORD_ERRORS:
                            record_errors.append(error)
                        continue
                    record['receive_timestamp_ns'] = int(
                        receive_timestamp_ns)
                    record['relative_path'] = relative
                    records[topic].append(record)
    for topic_records in records.values():
        topic_records.sort(key=lambda item: item['receive_timestamp_ns'])
    record_errors.sort(key=lambda item: (
        item['relative_path'], item['recorder_timestamp_ns'],
        item['topic'], item['mode']))
    parsed_topic_counts = {
        topic: len(records[topic]) for topic in sorted(wanted_topics)}
    for topic in wanted_topics:
        actual_counts.setdefault(topic, 0)
    failed_counts = {
        topic: failed_topic_counts[topic]
        for topic in sorted(failed_topic_counts)}
    inspection = {
        'complete': record_error_count == 0,
        'inventory_complete': True,
        'record_scan_complete': True,
        'fatal_error': None,
        'record_error_count': record_error_count,
        'record_errors': record_errors,
        'record_error_detail_limit': MAX_RECORDED_RECORD_ERRORS,
        'record_error_details_truncated': (
            record_error_count > len(record_errors)),
        'parsed_topic_counts': parsed_topic_counts,
        'failed_topic_counts': failed_counts,
    }
    return (records, total_rows, database_files, dict(actual_counts),
            receive_bounds, inspection)


def stamps_are_strictly_increasing(stamps):
    return all(current > previous
               for previous, current in zip(stamps, stamps[1:]))


def stamps_are_non_decreasing(stamps):
    return all(current >= previous
               for previous, current in zip(stamps, stamps[1:]))


def rate_from_stamps(stamps):
    if len(stamps) < 2:
        return 0.0
    elapsed_ns = stamps[-1] - stamps[0]
    if elapsed_ns <= 0:
        return 0.0
    return (len(stamps) - 1) * 1e9 / elapsed_ns


def median_period_rate_from_stamps(stamps):
    periods = sorted(
        int(current) - int(previous)
        for previous, current in zip(stamps, stamps[1:])
        if int(current) > int(previous))
    if not periods:
        return 0.0
    middle = len(periods) // 2
    if len(periods) % 2:
        median_period_ns = float(periods[middle])
    else:
        median_period_ns = (periods[middle - 1] + periods[middle]) / 2.0
    return 1e9 / median_period_ns


def maximum_gap_s(stamps):
    if len(stamps) < 2:
        return float('inf')
    return max(current - previous
               for previous, current in zip(stamps, stamps[1:])) / 1e9


def imu_gap_quality_summary(stamps):
    result = {
        'count': 0,
        'estimated_missing_samples': 0,
        'maximum_source_gap_s': 0.0,
        'details': [],
        'detail_limit': IMU_GAP_DETAIL_LIMIT,
        'details_truncated': False,
        'policy': 'record_forward_gap_continue',
    }
    threshold_ns = int(IMU_GAP_MARK_THRESHOLD_S * 1e9)
    for previous, current in zip(stamps, stamps[1:]):
        gap_ns = current - previous
        if gap_ns <= threshold_ns:
            continue
        missing = max(1, int(round(
            gap_ns / IMU_EXPECTED_PERIOD_NS)) - 1)
        result['count'] += 1
        result['estimated_missing_samples'] += missing
        result['maximum_source_gap_s'] = max(
            result['maximum_source_gap_s'], gap_ns / 1e9)
        if len(result['details']) < IMU_GAP_DETAIL_LIMIT:
            result['details'].append({
                'previous_stamp_ns': previous,
                'current_stamp_ns': current,
                'gap_s': gap_ns / 1e9,
                'estimated_missing_samples': missing,
            })
    result['details_truncated'] = (
        result['count'] > len(result['details']))
    return result


def minimum_gap_s(stamps):
    if len(stamps) < 2:
        return 0.0
    return min(current - previous
               for previous, current in zip(stamps, stamps[1:])) / 1e9


def _maximum_events_in_window(event_stamps_ns, window_ns=GAP_WINDOW_NS):
    return _maximum_weighted_events_in_window(
        ((int(value), 1) for value in event_stamps_ns), window_ns)


def _maximum_weighted_events_in_window(
        weighted_events, window_ns=GAP_WINDOW_NS):
    ordered = sorted(
        (int(stamp_ns), int(count))
        for stamp_ns, count in weighted_events if int(count) > 0)
    start = 0
    maximum = 0
    current_count = 0
    for value, count in ordered:
        current_count += count
        while ordered[start][0] < value - window_ns:
            current_count -= ordered[start][1]
            start += 1
        maximum = max(maximum, current_count)
    return maximum


def camera_gap_budget_summary(trigger_records, association_records):
    """Authenticate and combine schedule-slot and association gaps."""
    ordered_triggers = sorted(
        trigger_records,
        key=lambda record: (record['session_id'], record['sequence']))
    trigger_by_key = {
        (record['session_id'], int(record['sequence'])): record
        for record in ordered_triggers
    }
    association_gaps = sorted(
        (record for record in association_records
         if record.get('recoverable_gap')),
        key=lambda record: (record['session_id'], record['sequence']))
    identity_errors = []
    identity_error_count = 0
    schedule_gap_count = 0
    schedule_slots = []
    gap_intervals = []
    weighted_gap_events = []

    def record_identity_error(text):
        nonlocal identity_error_count
        identity_error_count += 1
        if len(identity_errors) < GAP_EVIDENCE_LIMIT:
            identity_errors.append(text)

    previous_by_session = {}
    for record in ordered_triggers:
        session_id = record['session_id']
        sequence = int(record['sequence'])
        schedule_slot = int(record['schedule_slot'])
        missed = int(record['missed_schedule_slots'])
        identity_valid = True
        if missed < 0 or schedule_slot - sequence != missed:
            record_identity_error(
                'slot=%d sequence=%d missed=%d' %
                (schedule_slot, sequence, missed))
            identity_valid = False
        previous = previous_by_session.get(session_id)
        if previous is None:
            missed_delta = missed
            first_skipped_slot = sequence
        else:
            sequence_delta = sequence - int(previous['sequence'])
            missed_delta = missed - int(previous['missed_schedule_slots'])
            slot_delta = schedule_slot - int(previous['schedule_slot'])
            if (sequence_delta != 1 or missed_delta < 0
                    or slot_delta != sequence_delta + missed_delta):
                record_identity_error(
                    'sequence=%d sequence_delta=%d slot_delta=%d '
                    'missed_delta=%d' %
                    (sequence, sequence_delta, slot_delta, missed_delta))
                identity_valid = False
            first_skipped_slot = int(previous['schedule_slot']) + 1
        if identity_valid and missed_delta:
            derived_skip_count = schedule_slot - first_skipped_slot
            if derived_skip_count != missed_delta:
                record_identity_error(
                    'sequence=%d derived_skips=%d missed_delta=%d' %
                    (sequence, derived_skip_count, missed_delta))
            else:
                schedule_gap_count += missed_delta
                last_skipped_slot = schedule_slot - 1
                gap_intervals.append(
                    (session_id, first_skipped_slot, last_skipped_slot))
                weighted_gap_events.append(
                    (int(record['header_stamp_ns']), missed_delta))
                retained = min(
                    GAP_EVIDENCE_LIMIT - len(schedule_slots),
                    missed_delta)
                if retained > 0:
                    schedule_slots.extend(range(
                        first_skipped_slot, first_skipped_slot + retained))
        previous_by_session[session_id] = record

    authenticated_association_count = 0
    for record in association_gaps:
        key = (record['session_id'], int(record['sequence']))
        trigger = trigger_by_key.get(key)
        if trigger is None:
            record_identity_error(
                'association gap has no TriggerEvent key %r' % (key,))
            continue
        authenticated_association_count += 1
        slot = int(trigger['schedule_slot'])
        gap_intervals.append((record['session_id'], slot, slot))
        weighted_gap_events.append((int(record['trigger_stamp_ns']), 1))

    gap_intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    maximum_consecutive = 0
    current_session = None
    current_first = 0
    current_last = -1
    for session_id, first_slot, last_slot in gap_intervals:
        if (session_id == current_session
                and first_slot <= current_last + 1):
            current_last = max(current_last, last_slot)
        else:
            if current_session is not None:
                maximum_consecutive = max(
                    maximum_consecutive, current_last - current_first + 1)
            current_session = session_id
            current_first = first_slot
            current_last = last_slot
    if current_session is not None:
        maximum_consecutive = max(
            maximum_consecutive, current_last - current_first + 1)

    planned_observation_count = len(trigger_records) + schedule_gap_count
    total_limit = max(
        2, (planned_observation_count + GAP_RATIO_DENOMINATOR - 1)
        // GAP_RATIO_DENOMINATOR)
    maximum_in_window = _maximum_weighted_events_in_window(
        weighted_gap_events)
    total_gap_count = schedule_gap_count + authenticated_association_count
    sequence_samples = [
        int(record['sequence'])
        for record in association_gaps[:GAP_EVIDENCE_LIMIT]]
    return {
        'count': total_gap_count,
        'association_count': len(association_gaps),
        'schedule_count': schedule_gap_count,
        'sequences': sequence_samples,
        'sequences_truncated': max(
            0, len(association_gaps) - len(sequence_samples)),
        'schedule_slots': schedule_slots,
        'schedule_slots_truncated': max(
            0, schedule_gap_count - len(schedule_slots)),
        'planned_observation_count': planned_observation_count,
        'identity_errors': identity_errors,
        'identity_error_count': identity_error_count,
        'identity_errors_truncated': max(
            0, identity_error_count - len(identity_errors)),
        'maximum_consecutive': maximum_consecutive,
        'maximum_in_60s': maximum_in_window,
        'cumulative_limit': total_limit,
        # Counts and windows remain in the report as quality evidence, but an
        # authenticated gap is never a reason to terminate or reject a run.
        'policy': 'annotate_and_continue',
        'within_budget': identity_error_count == 0,
    }


def lidar_gap_budget_summary(stamps, expected_rate_hz):
    missing_count = 0
    gap_interval_count = 0
    weighted_gap_events = []
    maximum_consecutive = 0
    gaps = []
    for previous, current in zip(stamps, stamps[1:]):
        periods = ((int(current) - int(previous)) * float(expected_rate_hz)
                   / 1_000_000_000.0)
        missing = (max(0, int(periods + 0.5) - 1)
                   if periods >= 1.5 else 0)
        if not missing:
            continue
        missing_count += missing
        gap_interval_count += 1
        maximum_consecutive = max(maximum_consecutive, missing)
        weighted_gap_events.append((int(current), missing))
        if len(gaps) < GAP_EVIDENCE_LIMIT:
            gaps.append({
                'previous_stamp_ns': int(previous),
                'current_stamp_ns': int(current),
                'missing_count': missing,
            })
    total_limit = max(
        2, (len(stamps) + GAP_RATIO_DENOMINATOR - 1)
        // GAP_RATIO_DENOMINATOR)
    maximum_in_window = _maximum_weighted_events_in_window(
        weighted_gap_events)
    return {
        'count': missing_count,
        'gaps': gaps,
        'gap_intervals': gap_interval_count,
        'gaps_truncated': max(0, gap_interval_count - len(gaps)),
        'maximum_consecutive': maximum_consecutive,
        'maximum_in_60s': maximum_in_window,
        'cumulative_limit': total_limit,
        'policy': 'annotate_and_continue',
        'within_budget': True,
    }


def _trigger_reference(record):
    return {
        'session_id': record['session_id'],
        'sequence': int(record['sequence']),
    }


def reconcile_trigger_stamp_evidence(trigger_records, evidence_records):
    """Reconcile camera evidence by source stamp, independent of bag order."""
    trigger_references_by_stamp = {}
    for record in trigger_records:
        stamp_ns = int(record['header_stamp_ns'])
        trigger_references_by_stamp.setdefault(stamp_ns, []).append(
            _trigger_reference(record))

    observed_counts = Counter(
        int(record['header_stamp_ns']) for record in evidence_records)
    missing = []
    extra = []
    duplicates = []
    for stamp_ns in sorted(
            set(trigger_references_by_stamp) | set(observed_counts)):
        references = trigger_references_by_stamp.get(stamp_ns, [])
        expected_count = len(references)
        observed_count = int(observed_counts.get(stamp_ns, 0))
        if observed_count < expected_count:
            missing.append({
                'stamp_ns': stamp_ns,
                'missing_count': expected_count - observed_count,
                'trigger_sequences': references,
            })
        if expected_count == 0 and observed_count:
            extra.append({
                'stamp_ns': stamp_ns,
                'count': observed_count,
            })

        # For a known trigger stamp, only records beyond the expected trigger
        # multiplicity are duplicates.  For an unknown stamp, the first record
        # is already "extra" and subsequent records are duplicate extras.
        duplicate_count = max(
            0, observed_count - max(expected_count, 1))
        if duplicate_count:
            duplicates.append({
                'stamp_ns': stamp_ns,
                'duplicate_count': duplicate_count,
                'observed_count': observed_count,
                'expected_count': expected_count,
                'trigger_sequences': references,
            })

    return {
        'expected_count': len(trigger_records),
        'observed_count': len(evidence_records),
        'missing_count': sum(item['missing_count'] for item in missing),
        'extra_count': sum(item['count'] for item in extra),
        'duplicate_count': sum(
            item['duplicate_count'] for item in duplicates),
        'missing': missing,
        'extra': extra,
        'duplicates': duplicates,
    }


def _compact_integer_ranges(values):
    ordered = sorted(set(int(value) for value in values))
    if not ordered:
        return 'none'
    ranges = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous
                      else '%d-%d' % (start, previous))
        start = previous = value
    ranges.append(str(start) if start == previous
                  else '%d-%d' % (start, previous))
    return ','.join(ranges)


def camera_mapping_error(topic, mapping, reference_label='TriggerEvent'):
    details = []
    if mapping['missing_count']:
        sequences = [
            reference['sequence']
            for item in mapping['missing']
            for reference in item['trigger_sequences']
        ]
        details.append(
            'missing_records=%d trigger_sequences=%s' %
            (mapping['missing_count'], _compact_integer_ranges(sequences)))
    if mapping['extra_count']:
        stamps = ','.join(
            '%dx%d' % (item['stamp_ns'], item['count'])
            for item in mapping['extra'])
        details.append('extra_records=%d stamps=%s' %
                       (mapping['extra_count'], stamps))
    if mapping['duplicate_count']:
        sequences = [
            reference['sequence']
            for item in mapping['duplicates']
            for reference in item['trigger_sequences']
        ]
        sequence_text = _compact_integer_ranges(sequences)
        duplicate_stamps = ','.join(
            '%dx%d' % (item['stamp_ns'], item['duplicate_count'])
            for item in mapping['duplicates'])
        details.append(
            'duplicate_records=%d trigger_sequences=%s stamps=%s' %
            (mapping['duplicate_count'], sequence_text, duplicate_stamps))
    if not details:
        return None
    return '%s %s stamp mapping mismatch: %s' % (
        topic, reference_label, '; '.join(details))


def _database_boundary_distance_ns(record, database_files):
    relative_path = record.get('relative_path')
    timestamp_ns = int(record['receive_timestamp_ns'])
    for database in database_files or []:
        if database.get('relative_path') != relative_path:
            continue
        first_ns = database.get('first_recorder_timestamp_ns')
        last_ns = database.get('last_recorder_timestamp_ns')
        distances = [abs(timestamp_ns - int(value))
                     for value in (first_ns, last_ns)
                     if value is not None]
        return min(distances) if distances else None
    return None


def _delivery_latency_outlier(topic, record, delta_ns, database_files,
                              trigger_sequences_by_stamp=None):
    evidence = {
        'topic': topic,
        'relative_path': record.get('relative_path'),
        'header_timestamp_ns': int(record['header_stamp_ns']),
        'recorder_timestamp_ns': int(record['receive_timestamp_ns']),
        'delta_ns': int(delta_ns),
        'nearest_database_boundary_delta_ns': (
            _database_boundary_distance_ns(record, database_files)),
    }
    if 'sequence' in record:
        evidence['sequence'] = int(record['sequence'])
    elif trigger_sequences_by_stamp is not None:
        evidence['trigger_sequences'] = list(
            trigger_sequences_by_stamp.get(record['header_stamp_ns'], []))
    return evidence


def _record_delivery_latency_outlier(summary, evidence):
    delta_ns = int(evidence['delta_ns'])
    if delta_ns > 0:
        summary['positive_over_limit_count'] += 1
        summary['maximum_positive_delta_ns'] = max(
            summary['maximum_positive_delta_ns'], delta_ns)
    else:
        summary['negative_over_limit_count'] += 1
        summary['minimum_negative_delta_ns'] = min(
            summary['minimum_negative_delta_ns'], delta_ns)
    if len(summary['outliers']) < MAX_RECORDED_DELIVERY_OUTLIERS:
        summary['outliers'].append(evidence)


def _association_timing_summary(samples, threshold_ns, absolute_limit):
    deltas = [int(delta_ns) for _, delta_ns in samples]
    offending = []
    positive_offending = []
    negative_offending = []
    for record, delta_ns in samples:
        evidence = {
            'session_id': record['session_id'],
            'sequence': int(record['sequence']),
            'delta_ns': int(delta_ns),
            'relative_path': record.get('relative_path'),
            'header_timestamp_ns': int(record['header_stamp_ns']),
            'source_receive_timestamp_ns': int(record['receive_stamp_ns']),
            'recorder_timestamp_ns': int(record['receive_timestamp_ns']),
        }
        if delta_ns > threshold_ns:
            positive_offending.append(evidence)
        elif delta_ns < -threshold_ns:
            negative_offending.append(evidence)
        comparison = abs(delta_ns) if absolute_limit else delta_ns
        if comparison > threshold_ns:
            offending.append(evidence)
    return {
        'sample_count': len(deltas),
        'threshold_ns': int(threshold_ns),
        'minimum_delta_ns': min(deltas, default=0),
        'maximum_delta_ns': max(deltas, default=0),
        'maximum_absolute_delta_ns': max(
            (abs(value) for value in deltas), default=0),
        'over_limit_count': len(offending),
        'over_limit': offending,
        'positive_over_limit_count': len(positive_offending),
        'positive_over_limit': positive_offending,
        'negative_over_limit_count': len(negative_offending),
        'negative_over_limit': negative_offending,
    }


def summarize_association_timing(association_records):
    source_samples = []
    ingest_samples = []
    for record in association_records:
        source_samples.append((
            record,
            record['receive_stamp_ns'] - record['header_stamp_ns']))
        ingest_samples.append((
            record,
            record['receive_timestamp_ns'] - record['receive_stamp_ns']))
    return {
        'source_header_to_receive': _association_timing_summary(
            source_samples, MAX_ASSOCIATION_SOURCE_DELTA_NS, True),
        'receive_to_recorder_ingest': _association_timing_summary(
            ingest_samples, MAX_ASSOCIATION_RECORDER_INGEST_NS, True),
    }


def association_timing_error(label, timing):
    if not timing['over_limit_count']:
        return None
    sequences = [item['sequence'] for item in timing['over_limit']]
    return (
        'association %s exceeds %.6fs for %d/%d records; '
        'max_abs=%.6fs; trigger_sequences=%s' %
        (label, timing['threshold_ns'] / 1e9,
         timing['over_limit_count'], timing['sample_count'],
         timing['maximum_absolute_delta_ns'] / 1e9,
         _compact_integer_ranges(sequences)))


def load_phc_health_log(path):
    health_path = Path(path)
    if not health_path.is_file():
        raise FileNotFoundError(
            'PHC health log is missing: %s' % health_path)
    statuses = []
    with health_path.open('r', encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            status = None
            for token in line.split():
                if token.startswith('status='):
                    status = token.split('=', 1)[1]
                    break
            if status not in ('GREEN', 'DEGRADED', 'FAIL'):
                raise ValueError(
                    'invalid PHC health status on line %d' % line_number)
            statuses.append(status)
    if not statuses:
        raise ValueError('PHC health log contains no status records')
    counts = Counter(statuses)
    if counts['FAIL']:
        worst = 'FAIL'
    elif counts['DEGRADED']:
        worst = 'DEGRADED'
    else:
        worst = 'GREEN'
    return {
        'records': len(statuses),
        'status_counts': dict(counts),
        'worst_status': worst,
        'last_status': statuses[-1],
    }


def validate(metadata_path, health_path, bag_uri=None,
             lidar_rate_min_hz=8.5, lidar_rate_max_hz=11.5,
             lidar_max_gap_s=HARD_LIDAR_MAX_GAP_S, camera_rate_hz=10.0,
             min_capture_duration_s=10.0, phc_health_path=None,
             runtime_annotations_path=None):
    if not (0.0 < lidar_rate_min_hz <= lidar_rate_max_hz):
        raise ValueError('invalid LiDAR rate limits')
    if lidar_max_gap_s <= 0.0:
        raise ValueError('LiDAR maximum gap must be positive')
    if camera_rate_hz <= 0.0:
        raise ValueError('camera rate must be positive')
    if min_capture_duration_s <= 0.0:
        raise ValueError('minimum capture duration must be positive')
    effective_lidar_max_gap_s = min(
        lidar_max_gap_s, HARD_LIDAR_MAX_GAP_S)
    errors = []
    warnings = []
    phc_health = {}
    supervisor_runtime_annotations = {
        'count': 0,
        'records': [],
        'records_truncated': 0,
    }
    if phc_health_path is not None:
        try:
            phc_health = load_phc_health_log(phc_health_path)
            if phc_health['worst_status'] == 'FAIL':
                errors.append('PHC health log contains a FAIL window')
            elif phc_health['worst_status'] == 'DEGRADED':
                warnings.append(
                    'PHC rolling window was DEGRADED but remained within '
                    'the NMEA-only capture limits')
        except Exception as exc:
            errors.append('PHC health log validation failed: %s' % exc)
    if runtime_annotations_path is not None:
        try:
            annotation_path = Path(runtime_annotations_path)
            if not annotation_path.is_file():
                raise FileNotFoundError(str(annotation_path))
            annotation_count = 0
            retained_records = []
            with annotation_path.open('r', encoding='utf-8') as stream:
                for line in stream:
                    record = line.strip()
                    if not record:
                        continue
                    annotation_count += 1
                    if len(retained_records) < 256:
                        retained_records.append(record)
            supervisor_runtime_annotations['count'] = annotation_count
            supervisor_runtime_annotations['records'] = retained_records
            supervisor_runtime_annotations['records_truncated'] = max(
                0, annotation_count - len(retained_records))
            if annotation_count:
                warnings.append(
                    'supervisor recorded %d runtime anomaly transitions; '
                    'capture continued' % annotation_count)
        except Exception as exc:
            errors.append(
                'runtime annotation log validation failed: %s' % exc)
    info, counts, duration_ns, total_count = load_bag_information(
        metadata_path)
    if info.get('storage_identifier') not in (None, 'sqlite3'):
        errors.append('unexpected rosbag storage identifier: %s' %
                      info.get('storage_identifier'))
    if duration_ns <= 0:
        errors.append('rosbag duration is zero/invalid')
    for topic in REQUIRED_TOPICS:
        if counts.get(topic, 0) <= 0:
            errors.append('required topic has no messages: %s' % topic)
    types = metadata_topic_types(info)
    formats = metadata_serialization_formats(info)
    for topic, expected_type in EXPECTED_TOPIC_TYPES.items():
        if (topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS
                and topic not in types):
            # Historical bags predate the dedicated evidence topics. Their
            # recorded marker is not rewritten; new capture orchestration
            # requires these publisher/subscriber endpoints before triggering.
            continue
        if types.get(topic) != expected_type:
            errors.append(
                'metadata topic type mismatch for %s: expected %s got %s' %
                (topic, expected_type, types.get(topic)))
        if formats.get(topic) != 'cdr':
            errors.append(
                'metadata serialization format for %s is %s, expected cdr' %
                (topic, formats.get(topic)))
    if total_count != sum(counts.values()):
        errors.append(
            'metadata total message_count=%d differs from topic sum=%d' %
            (total_count, sum(counts.values())))

    camera_counts = {
        topic: counts.get(topic, 0) for topic in CAMERA_EVIDENCE_TOPICS
    }
    unassociated_camera_counts = {
        topic: counts.get(topic, 0)
        for topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS
    }
    if (unassociated_camera_counts['/camera/unassociated_image_raw']
            != unassociated_camera_counts[
                '/camera/unassociated_camera_info']):
        errors.append(
            'unassociated camera Image/CameraInfo counts differ: %s' %
            unassociated_camera_counts)
    if (camera_counts['/camera/frame_trigger_association']
            != camera_counts['/camera/trigger_event']
            + unassociated_camera_counts[
                '/camera/unassociated_image_raw']):
        errors.append(
            'camera trigger/association/unassociated evidence counts differ: '
            'sync=%s unassociated=%s' %
            (camera_counts, unassociated_camera_counts))
    if (camera_counts['/camera/image_raw']
            != camera_counts['/camera/camera_info']):
        errors.append('camera Image/CameraInfo counts differ: %s' %
                      camera_counts)
    if (camera_counts['/camera/image_raw']
            > camera_counts['/camera/trigger_event']):
        errors.append('camera image count exceeds trigger count: %s' %
                      camera_counts)
    if min((camera_counts['/camera/image_raw'],
            camera_counts['/camera/camera_info']), default=0) < 2:
        errors.append(
            'fewer than two synchronized camera frames were recorded')

    health = {}
    health_recoverable_imu_gaps = 0
    imu_crc_errors = 0
    unassociated_camera_frames = 0
    health_file = Path(health_path)
    if health_file.is_file():
        with health_file.open('r', encoding='utf-8') as stream:
            health = json.load(stream)
        if health.get('schema_version') != 6:
            errors.append(
                'new five-sensor validation requires guard schema 6')
        if health.get('runtime_fault_policy') != 'annotate_and_continue':
            errors.append(
                'guard runtime fault policy is not annotate_and_continue')
        for fault in health.get('faults', []):
            errors.append('live guard fault: %s' % fault)
        for annotation in health.get('runtime_annotations', []):
            warnings.append(
                'live runtime anomaly was annotated; capture continued: %s' %
                annotation)
        if not health.get('terminal', False):
            errors.append('guard health snapshot is not terminal')
        if not health.get('clean_shutdown', False):
            errors.append('guard did not report a clean shutdown')
        events = int(health.get('trigger_events', 0))
        associations = int(health.get('frame_associations', 0))
        matched = int(health.get('matched_frames', 0))
        unassociated_camera_frames = int(
            health.get('unassociated_camera_frames', 0))
        recoverable_camera_gaps = int(
            health.get('recoverable_camera_gaps', 0))
        recoverable_camera_schedule_gaps = int(
            health.get('recoverable_camera_schedule_gaps', 0))
        paired = int(health.get(
            'paired_trigger_association_evidence', 0))
        if (associations != events + unassociated_camera_frames
                or paired != events):
            errors.append(
                'guard terminal counts differ: events=%d associations=%d '
                'paired=%d unassociated=%d' %
                (events, associations, paired, unassociated_camera_frames))
        if events != matched + recoverable_camera_gaps:
            errors.append(
                'guard camera accounting differs: events=%d matched=%d '
                'recoverable_gaps=%d' %
                (events, matched, recoverable_camera_gaps))
        reported_camera_total_gaps = int(health.get(
            'recoverable_camera_total_gaps',
            recoverable_camera_gaps + recoverable_camera_schedule_gaps))
        if reported_camera_total_gaps != (
                recoverable_camera_gaps
                + recoverable_camera_schedule_gaps
                + unassociated_camera_frames):
            errors.append(
                'guard recoverable camera total gap count is inconsistent')
        bag_guard_pairs = (
            ('/camera/trigger_event', events),
            ('/camera/frame_trigger_association', associations),
            ('/camera/image_raw', matched),
            ('/camera/camera_info', matched),
            ('/camera/unassociated_image_raw',
             unassociated_camera_frames),
            ('/camera/unassociated_camera_info',
             unassociated_camera_frames),
        )
        for topic, guard_count in bag_guard_pairs:
            if counts.get(topic, 0) != guard_count:
                errors.append(
                    'bag/guard count mismatch for %s: bag=%d guard=%d' %
                    (topic, counts.get(topic, 0), guard_count))
        if health.get('pending_unpaired_trigger_events', 0) != 0:
            errors.append('guard ended with unpaired trigger events')
        if health.get('pending_unpaired_associations', 0) != 0:
            errors.append('guard ended with unpaired associations')
        if not health.get('trigger_diagnostics'):
            errors.append('guard has no terminal GPIO diagnostics')
        if not health.get('camera_diagnostics'):
            errors.append('guard has no terminal camera diagnostics')
        if not health.get('imu_diagnostics'):
            errors.append('guard has no terminal HI14 diagnostics')
        else:
            imu_diagnostics = health['imu_diagnostics']
            try:
                imu_crc_errors = int(
                    imu_diagnostics.get('crc_errors', 0))
            except (TypeError, ValueError):
                errors.append('guard HI14 crc_errors is not an integer')
                imu_crc_errors = 0
            if imu_crc_errors < 0:
                errors.append('guard HI14 crc_errors is negative')
                imu_crc_errors = 0
            if imu_diagnostics.get('crc_discard_policy') != (
                    'drop_bad_frame_continue'):
                errors.append('guard HI14 CRC discard policy differs from '
                              'contract')
            if imu_diagnostics.get('device_time_gap_policy') != (
                    'record_forward_gap_continue'):
                errors.append('guard HI14 device-time gap policy differs '
                              'from contract')
            if imu_diagnostics.get('serial_stale_basis') != (
                    'raw_serial_bytes'):
                errors.append('guard HI14 serial-stale basis differs from '
                              'contract')
        try:
            health_recoverable_imu_gaps = int(
                health.get('recoverable_imu_gaps', 0))
        except (TypeError, ValueError):
            errors.append('guard recoverable_imu_gaps is not an integer')
            health_recoverable_imu_gaps = 0
        if health_recoverable_imu_gaps < 0:
            errors.append('guard recoverable_imu_gaps is negative')
            health_recoverable_imu_gaps = 0
        if health.get('imu_bad_frame_policy') != (
                'drop_crc_bad_frame_and_continue'):
            errors.append('guard HI14 bad-frame policy differs from contract')
        if not health.get('gnss_diagnostics'):
            errors.append('guard has no terminal GNSS diagnostics')
        if health.get('aux_sensors_ready') is not True:
            errors.append('guard did not finish with HI14/GNSS streams ready')
        if health.get('gnss_antenna_setup') != 'dual_antenna':
            errors.append('guard GNSS antenna setup is not dual_antenna')
        if health.get('gnss_nav_crc_policy') != (
                'not_evaluated_by_operator_requirement'):
            errors.append('guard GNSS NAV CRC policy differs from contract')
    else:
        errors.append('final health snapshot is missing: %s' % health_path)

    duration_s = duration_ns / 1e9
    database_files = None
    actual_topic_counts = None
    receive_bounds = None
    lidar_rate = None
    lidar_gap = None
    measured_camera_rate = None
    camera_gap = None
    camera_min_gap = None
    camera_activity_duration_s = None
    maximum_header_receive_delta_s = None
    lidar_camera_coverage = None
    five_sensor_coverage = None
    sensor_quality = None
    camera_trigger_mapping = None
    camera_unassociated_mapping = None
    association_timing = None
    delivery_latency = {
        'threshold_ns': MAX_HEADER_RECEIVE_DELTA_NS,
        'semantics': (
            'positive camera recorder latency is buffered delivery evidence; '
            'negative latency, source timing, identity and completeness remain '
            'fail-closed'),
        'positive_over_limit_count': 0,
        'negative_over_limit_count': 0,
        'maximum_positive_delta_ns': 0,
        'minimum_negative_delta_ns': 0,
        'outliers': [],
        'outlier_detail_limit': MAX_RECORDED_DELIVERY_OUTLIERS,
        'outlier_details_truncated': False,
    }
    camera_gap_quality = None
    lidar_gap_quality = None
    imu_gap_quality = None
    database_inspection = {
        'complete': False,
        'inventory_complete': False,
        'record_scan_complete': False,
        'fatal_error': None,
        'record_error_count': 0,
        'record_errors': [],
        'record_error_detail_limit': MAX_RECORDED_RECORD_ERRORS,
        'record_error_details_truncated': False,
        'parsed_topic_counts': None,
        'failed_topic_counts': None,
    }
    if bag_uri is not None:
        try:
            relative_paths = relative_database_paths(info)
            if not relative_paths:
                raise ValueError('metadata has no database file list')
            wanted = set(REQUIRED_TOPICS)
            wanted.update(
                topic for topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS
                if topic in types)
            (records, row_count, database_files, actual_topic_counts,
             receive_bounds, database_inspection) = inspect_databases(
                bag_uri, relative_paths, wanted)
            if database_inspection['record_error_count']:
                first_record_error = database_inspection['record_errors'][0]
                errors.append(
                    'bag record validation failed for %d message(s); first '
                    '%s at %d: %s; see '
                    'database_inspection.record_errors' % (
                        database_inspection['record_error_count'],
                        first_record_error['topic'],
                        first_record_error['recorder_timestamp_ns'],
                        first_record_error['message']))
            if row_count != total_count:
                errors.append(
                    'sqlite row count=%d differs from metadata total=%d' %
                    (row_count, total_count))
            for topic in sorted(set(counts) | set(actual_topic_counts)):
                metadata_count = counts.get(topic, 0)
                sqlite_count = actual_topic_counts.get(topic, 0)
                if metadata_count != sqlite_count:
                    errors.append(
                        'sqlite/metadata topic count mismatch for %s: '
                        'sqlite=%d metadata=%d' %
                        (topic, sqlite_count, metadata_count))
            expected_file_counts = metadata_file_counts(info)
            if (expected_file_counts
                    and sum(expected_file_counts.values()) != total_count):
                errors.append(
                    'metadata per-file message counts do not sum to total')
            for database_file in database_files:
                relative = database_file['relative_path']
                expected_count = expected_file_counts.get(relative)
                if (expected_count is not None
                        and expected_count
                        != database_file['message_count']):
                    errors.append(
                        'sqlite/metadata count mismatch for %s: %d vs %d' %
                         (relative, database_file['message_count'],
                          expected_count))

            trigger_records = records['/camera/trigger_event']
            association_records = records[
                '/camera/frame_trigger_association']
            unassociated_association_records = [
                record for record in association_records
                if record.get('unassociated_frame')]
            trigger_association_records = [
                record for record in association_records
                if not record.get('unassociated_frame')]
            trigger_records_by_sequence = sorted(
                trigger_records,
                key=lambda item: (item['session_id'], item['sequence']))
            association_records_by_sequence = sorted(
                trigger_association_records,
                key=lambda item: (item['session_id'], item['sequence']))
            camera_gap_quality = camera_gap_budget_summary(
                trigger_records, association_records)
            resync_sequences = [
                int(record['sequence']) for record in association_records
                if (record['matched'] and record['association_state']
                    == ASSOCIATION_STATE_RESYNC)]
            camera_gap_quality['resync_sequences'] = resync_sequences
            camera_gap_quality['excluded_from_clean_groups'] = sorted(
                set(camera_gap_quality['sequences'] + resync_sequences))
            camera_gap_quality['excluded_schedule_slots'] = list(
                camera_gap_quality['schedule_slots'])
            camera_gap_quality['usable_locked_match_count'] = sum(
                1 for record in association_records
                if (record['matched'] and record['association_state']
                    == ASSOCIATION_STATE_LOCKED))
            if not camera_gap_quality['within_budget']:
                errors.append(
                    'camera schedule/association identity evidence is '
                    'inconsistent: %s' %
                    camera_gap_quality)
            elif camera_gap_quality['count']:
                warnings.append(
                    'camera gaps were explicitly excluded: sequences=%s '
                    'schedule_slots=%s' %
                    (_compact_integer_ranges(
                        camera_gap_quality['sequences']),
                     _compact_integer_ranges(
                        camera_gap_quality['schedule_slots'])))
            if int(health.get('recoverable_camera_gaps', 0)) != (
                    camera_gap_quality['association_count']):
                errors.append(
                    'guard/database recoverable camera association gap count '
                    'differs: '
                    'guard=%s database=%d' %
                    (health.get('recoverable_camera_gaps', 0),
                     camera_gap_quality['association_count']))
            if int(health.get(
                    'recoverable_camera_schedule_gaps', 0)) != (
                    camera_gap_quality['schedule_count']):
                errors.append(
                    'guard/database recoverable camera schedule gap count '
                    'differs: guard=%s database=%d' %
                    (health.get('recoverable_camera_schedule_gaps', 0),
                     camera_gap_quality['schedule_count']))
            if unassociated_camera_frames != len(
                    unassociated_association_records):
                errors.append(
                    'guard/database unassociated camera frame count differs: '
                    'guard=%d database=%d' %
                    (unassociated_camera_frames,
                     len(unassociated_association_records)))
            camera_diagnostics = health.get('camera_diagnostics', {})
            try:
                diagnostic_unmatched = int(
                    camera_diagnostics.get('unmatched_frames', '0'))
                diagnostic_unassociated_published = int(
                    camera_diagnostics.get(
                        'published_unassociated_pairs', '0'))
            except (TypeError, ValueError):
                errors.append(
                    'terminal camera unassociated counters are not integers')
            else:
                if diagnostic_unmatched != len(
                        unassociated_association_records):
                    errors.append(
                        'camera diagnostic/database unmatched frame count '
                        'differs: diagnostic=%d database=%d' %
                        (diagnostic_unmatched,
                         len(unassociated_association_records)))
                if diagnostic_unassociated_published != len(
                        unassociated_association_records):
                    errors.append(
                        'camera diagnostic/database unassociated publication '
                        'count differs: diagnostic=%d database=%d' %
                        (diagnostic_unassociated_published,
                         len(unassociated_association_records)))
            trigger_diagnostics = health.get('trigger_diagnostics', {})
            try:
                diagnostic_missed_schedule_slots = int(
                    trigger_diagnostics.get('missed_schedule_slots', ''))
            except (TypeError, ValueError):
                errors.append(
                    'terminal GPIO diagnostic missed_schedule_slots is not '
                    'an integer')
            else:
                if (diagnostic_missed_schedule_slots
                        != camera_gap_quality['schedule_count']):
                    errors.append(
                        'GPIO/database missed schedule slot count differs: '
                        'diagnostic=%d database=%d' %
                        (diagnostic_missed_schedule_slots,
                         camera_gap_quality['schedule_count']))
            recoverable_gap_keys = {
                (record['session_id'], record['sequence'])
                for record in association_records
                if record.get('recoverable_gap')}
            matched_trigger_records = [
                record for record in trigger_records_by_sequence
                if (record['session_id'], record['sequence'])
                not in recoverable_gap_keys]

            lidar_camera_coverage = {}
            camera_trigger_mapping = {}
            camera_unassociated_mapping = {}
            association_timing = {}

            stamps = {
                topic: [record['header_stamp_ns']
                        for record in records.get(topic, [])]
                for topic in set(ALL_CAMERA_EVIDENCE_TOPICS) | {'/iv_points'}
            }
            trigger_stamps = [
                record['header_stamp_ns']
                for record in trigger_records_by_sequence]
            stamps['/camera/trigger_event'] = trigger_stamps
            trigger_sequences_by_stamp = {}
            for record in trigger_records_by_sequence:
                trigger_sequences_by_stamp.setdefault(
                    record['header_stamp_ns'], []).append(
                        int(record['sequence']))
            for topic in ('/camera/image_raw', '/camera/camera_info'):
                mapping = reconcile_trigger_stamp_evidence(
                    matched_trigger_records, records[topic])
                mapping['complete'] = (
                    database_inspection['failed_topic_counts'].get(
                        topic, 0) == 0
                    and database_inspection['parsed_topic_counts'][topic]
                    == actual_topic_counts.get(topic, 0))
                camera_trigger_mapping[topic] = mapping
                mapping_error = camera_mapping_error(topic, mapping)
                if mapping_error is not None:
                    errors.append(mapping_error)

            for topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS:
                evidence_records = records.get(topic, [])
                mapping = reconcile_trigger_stamp_evidence(
                    unassociated_association_records, evidence_records)
                mapping['complete'] = (
                    database_inspection['failed_topic_counts'].get(
                        topic, 0) == 0
                    and database_inspection['parsed_topic_counts'].get(
                        topic, 0) == actual_topic_counts.get(topic, 0))
                camera_unassociated_mapping[topic] = mapping
                mapping_error = camera_mapping_error(
                    topic, mapping, 'unassociated-association receive')
                if mapping_error is not None:
                    errors.append(mapping_error)
            if unassociated_association_records:
                warnings.append(
                    'unassociated camera frames were preserved outside clean '
                    'synchronized topics: frame_ids=%s' %
                    _compact_integer_ranges(
                        record['camera_frame_id']
                        for record in unassociated_association_records))

            # Association timing is decomposed below into source latency and
            # recorder ingest latency.  Do not fold those two clocks back into
            # the generic header-to-recorder check here.
            anchored_topics = (
                set(ALL_CAMERA_EVIDENCE_TOPICS)
                - {'/camera/frame_trigger_association'}) | {'/iv_points'}
            header_receive_deltas = []
            for topic in anchored_topics:
                for record in records.get(topic, []):
                    signed_delta_ns = (
                        record['receive_timestamp_ns']
                        - record['header_stamp_ns'])
                    absolute_delta_ns = abs(signed_delta_ns)
                    header_receive_deltas.append(absolute_delta_ns)
                    if (topic == '/iv_points'
                            and absolute_delta_ns
                            > MAX_HEADER_RECEIVE_DELTA_NS):
                        errors.append(
                            '%s header/recorder timestamp delta %.6fs exceeds '
                            '%.6fs' %
                            (topic, absolute_delta_ns / 1e9,
                             MAX_HEADER_RECEIVE_DELTA_NS / 1e9))
                    elif (topic != '/iv_points'
                          and signed_delta_ns
                          < -MAX_HEADER_RECEIVE_DELTA_NS):
                        evidence = _delivery_latency_outlier(
                            topic, record, signed_delta_ns, database_files,
                            trigger_sequences_by_stamp)
                        _record_delivery_latency_outlier(
                            delivery_latency, evidence)
                        errors.append(
                            '%s recorder timestamp precedes source header by '
                            '%.6fs' %
                            (topic, -signed_delta_ns / 1e9))
                    elif (topic != '/iv_points'
                          and signed_delta_ns
                          > MAX_HEADER_RECEIVE_DELTA_NS):
                        evidence = _delivery_latency_outlier(
                            topic, record, signed_delta_ns, database_files,
                            trigger_sequences_by_stamp)
                        _record_delivery_latency_outlier(
                            delivery_latency, evidence)
            maximum_header_receive_delta_s = (
                max(header_receive_deltas, default=0) / 1e9)

            lidar_stamps = stamps['/iv_points']
            if not stamps_are_strictly_increasing(lidar_stamps):
                errors.append('recorded LiDAR header stamps are not strictly '
                              'increasing')
            # Missing LiDAR frames are reported separately below. Estimate the
            # cadence of frames that did arrive so authenticated gaps do not
            # masquerade as a permanent source-rate fault.
            lidar_rate = median_period_rate_from_stamps(lidar_stamps)
            if not (lidar_rate_min_hz <= lidar_rate
                    <= lidar_rate_max_hz):
                errors.append(
                    'recorded LiDAR stamp rate %.3fHz outside [%.3f, %.3f]' %
                     (lidar_rate, lidar_rate_min_hz, lidar_rate_max_hz))
            lidar_gap = maximum_gap_s(lidar_stamps)
            lidar_gap_quality = lidar_gap_budget_summary(
                lidar_stamps, camera_rate_hz)
            if not lidar_gap_quality['within_budget']:
                errors.append(
                    'inferred LiDAR gaps exceed bounded policy: %s' %
                    lidar_gap_quality)
            elif lidar_gap_quality['count']:
                warnings.append(
                    'inferred LiDAR missing frames were explicitly recorded: '
                    'count=%d' % lidar_gap_quality['count'])
            elif lidar_gap > effective_lidar_max_gap_s:
                errors.append(
                    'recorded LiDAR maximum stamp gap %.3fs exceeds %.3fs '
                    'without a whole missing-frame explanation' %
                    (lidar_gap, effective_lidar_max_gap_s))
            if int(health.get('recoverable_lidar_gaps', 0)) != (
                    lidar_gap_quality['count']):
                errors.append(
                    'guard/database inferred LiDAR gap count differs: '
                    'guard=%s database=%d' %
                    (health.get('recoverable_lidar_gaps', 0),
                     lidar_gap_quality['count']))

            if not stamps_are_strictly_increasing(trigger_stamps):
                errors.append('recorded camera trigger stamps are not '
                              'strictly increasing')
            if len(trigger_records_by_sequence) >= 2:
                camera_schedule_slot_span = (
                    int(trigger_records_by_sequence[-1]['schedule_slot'])
                    - int(trigger_records_by_sequence[0]['schedule_slot']))
                camera_stamp_span_ns = (
                    int(trigger_records_by_sequence[-1]['header_stamp_ns'])
                    - int(trigger_records_by_sequence[0]['header_stamp_ns']))
                measured_camera_rate = (
                    camera_schedule_slot_span * 1e9 / camera_stamp_span_ns
                    if (camera_schedule_slot_span > 0
                        and camera_stamp_span_ns > 0)
                    else 0.0)
            else:
                measured_camera_rate = 0.0
            if (len(trigger_stamps) >= MIN_RATE_SAMPLE_COUNT
                    and not (camera_rate_hz - 0.5 <= measured_camera_rate
                             <= camera_rate_hz + 0.5)):
                errors.append(
                    'recorded camera trigger rate %.3fHz is not %.3fHz' %
                    (measured_camera_rate, camera_rate_hz))
            if len(trigger_stamps) >= 2:
                camera_gap = maximum_gap_s(trigger_stamps)
                camera_min_gap = minimum_gap_s(trigger_stamps)
                camera_max_gap_s = 1.5 / camera_rate_hz
                normalized_camera_periods_s = []
                for previous, current in zip(
                        trigger_records_by_sequence,
                        trigger_records_by_sequence[1:]):
                    schedule_slot_delta = (
                        int(current['schedule_slot'])
                        - int(previous['schedule_slot']))
                    if schedule_slot_delta <= 0:
                        continue
                    normalized_camera_periods_s.append(
                        (int(current['header_stamp_ns'])
                         - int(previous['header_stamp_ns']))
                        / schedule_slot_delta / 1e9)
                normalized_camera_max_gap = max(
                    normalized_camera_periods_s, default=float('inf'))
                normalized_camera_min_gap = min(
                    normalized_camera_periods_s, default=0.0)
                if normalized_camera_max_gap > camera_max_gap_s:
                    errors.append(
                        'recorded camera normalized trigger period %.3fs '
                        'exceeds %.3fs' %
                        (normalized_camera_max_gap, camera_max_gap_s))
                camera_min_gap_s = 0.5 / camera_rate_hz
                if normalized_camera_min_gap < camera_min_gap_s:
                    errors.append(
                        'recorded camera normalized trigger period %.3fs is '
                        'below %.3fs' %
                        (normalized_camera_min_gap, camera_min_gap_s))
            if trigger_stamps:
                camera_activity_duration_s = (
                    (trigger_stamps[-1] - trigger_stamps[0]) / 1e9
                    + 1.0 / camera_rate_hz)
                if camera_activity_duration_s < min_capture_duration_s:
                    errors.append(
                        'camera active duration %.3fs is shorter than required '
                        '%.3fs' %
                        (camera_activity_duration_s, min_capture_duration_s))

            trigger_by_key = {}
            for record in trigger_records:
                key = (record['session_id'], record['sequence'])
                if key in trigger_by_key:
                    errors.append('duplicate TriggerEvent key %r' % (key,))
                trigger_by_key[key] = record
            association_by_key = {}
            for record in trigger_association_records:
                key = (record['session_id'], record['sequence'])
                if key in association_by_key:
                    errors.append(
                        'duplicate FrameTriggerAssociation key %r' % (key,))
                association_by_key[key] = record
                event = trigger_by_key.get(key)
                if event is None:
                    errors.append('association has no TriggerEvent key %r' %
                                  (key,))
                elif (record['trigger_stamp_ns']
                      != event['header_stamp_ns']
                      or (record['matched'] and record['header_stamp_ns']
                          != event['header_stamp_ns'])
                      or record['trigger_monotonic_ns']
                      != event['trigger_monotonic_ns']):
                    errors.append(
                        'association evidence differs from TriggerEvent for '
                        'key %r' % (key,))
            for key in trigger_by_key:
                if key not in association_by_key:
                    errors.append('TriggerEvent has no association key %r' %
                                  (key,))

            association_timing = summarize_association_timing(
                [record for record in association_records
                 if record['matched']])
            association_timing['complete'] = (
                database_inspection['failed_topic_counts'].get(
                    '/camera/frame_trigger_association', 0) == 0
                and database_inspection['parsed_topic_counts'][
                    '/camera/frame_trigger_association']
                == actual_topic_counts.get(
                    '/camera/frame_trigger_association', 0))
            association_timing['parsed_count'] = len(association_records)
            association_timing['sqlite_count'] = actual_topic_counts.get(
                '/camera/frame_trigger_association', 0)
            source_timing_error = association_timing_error(
                'source header->receive',
                association_timing['source_header_to_receive'])
            if source_timing_error is not None:
                errors.append(source_timing_error)

            ingest_timing = association_timing[
                'receive_to_recorder_ingest']
            if ingest_timing['negative_over_limit_count']:
                negative_timing = dict(ingest_timing)
                negative_timing['over_limit_count'] = ingest_timing[
                    'negative_over_limit_count']
                negative_timing['over_limit'] = ingest_timing[
                    'negative_over_limit']
                timing_error = association_timing_error(
                    'recorder timestamp before source receive',
                    negative_timing)
                if timing_error is not None:
                    errors.append(timing_error)
            for evidence in (
                    ingest_timing['positive_over_limit']
                    + ingest_timing['negative_over_limit']):
                record = association_by_key.get((
                    evidence['session_id'], evidence['sequence']))
                if record is None:
                    continue
                delivery_evidence = {
                    'topic': '/camera/frame_trigger_association',
                    'relative_path': record.get('relative_path'),
                    'header_timestamp_ns': int(record['header_stamp_ns']),
                    'source_receive_timestamp_ns': int(
                        record['receive_stamp_ns']),
                    'recorder_timestamp_ns': int(
                        record['receive_timestamp_ns']),
                    'delta_ns': int(evidence['delta_ns']),
                    'sequence': int(record['sequence']),
                    'nearest_database_boundary_delta_ns': (
                        _database_boundary_distance_ns(
                            record, database_files)),
                }
                _record_delivery_latency_outlier(
                    delivery_latency, delivery_evidence)

            session_ids = {record['session_id']
                           for record in trigger_records}
            if len(session_ids) > 1:
                errors.append('capture contains multiple trigger sessions')
            sequences = [record['sequence']
                         for record in trigger_records_by_sequence]
            if any(current != previous + 1 for previous, current in
                   zip(sequences, sequences[1:])):
                errors.append('TriggerEvent sequence is not contiguous')
            trigger_monotonic = [record['trigger_monotonic_ns']
                                 for record in trigger_records_by_sequence]
            if not stamps_are_strictly_increasing(trigger_monotonic):
                errors.append(
                    'TriggerEvent monotonic stamps are not increasing')

            epochs = {record['acquisition_epoch']
                      for record in association_records}
            if len(epochs) > 1:
                errors.append('capture contains multiple acquisition epochs')
            camera_ids = [
                record['camera_frame_id']
                for record in sorted(
                    (record for record in association_records
                     if (record['matched']
                         or record.get('unassociated_frame'))),
                    key=lambda item: item['receive_monotonic_ns'])]
            if any(current != previous + 1 for previous, current in
                   zip(camera_ids, camera_ids[1:])):
                errors.append('camera frame IDs are not contiguous')

            ready_records = records['/camera/hardware_trigger_ready']
            if not any(record['value'] for record in ready_records):
                errors.append('bag does not contain '
                              'hardware_trigger_ready=true')
            if trigger_records:
                camera_start_receive_ns = trigger_records[0][
                    'receive_timestamp_ns']
                camera_end_receive_ns = max(
                    record['receive_timestamp_ns']
                    for topic in ALL_CAMERA_EVIDENCE_TOPICS
                    for record in records.get(topic, []))
                ready_before_start = [
                    record for record in ready_records
                    if (record['receive_timestamp_ns']
                        <= camera_start_receive_ns)
                ]
                if (not ready_before_start
                        or not ready_before_start[-1]['value']):
                    errors.append(
                        'hardware trigger was not ready at camera start')
                if any(not record['value'] for record in ready_records
                       if camera_start_receive_ns
                       <= record['receive_timestamp_ns']
                       <= camera_end_receive_ns):
                    errors.append(
                        'hardware_trigger_ready=false during camera activity')

                lidar_records = records['/iv_points']
                if lidar_records:
                    lidar_first_receive_ns = lidar_records[0][
                        'receive_timestamp_ns']
                    lidar_last_receive_ns = lidar_records[-1][
                        'receive_timestamp_ns']
                    lidar_camera_coverage = {
                        'complete': all(
                            database_inspection['failed_topic_counts'].get(
                                topic, 0) == 0
                            for topic in ALL_CAMERA_EVIDENCE_TOPICS
                            + ('/iv_points',)
                            if topic in records),
                        'camera_start_receive_ns': camera_start_receive_ns,
                        'camera_end_receive_ns': camera_end_receive_ns,
                        'lidar_first_receive_ns': lidar_first_receive_ns,
                        'lidar_last_receive_ns': lidar_last_receive_ns,
                        'tolerance_s': (
                            LIDAR_CAMERA_COVERAGE_TOLERANCE_NS / 1e9),
                    }
                    if (lidar_first_receive_ns
                            > camera_start_receive_ns
                            + LIDAR_CAMERA_COVERAGE_TOLERANCE_NS):
                        errors.append(
                            'LiDAR recorder coverage starts too late for '
                            'camera activity')
                    if (lidar_last_receive_ns
                            < camera_end_receive_ns
                            - LIDAR_CAMERA_COVERAGE_TOLERANCE_NS):
                        errors.append(
                            'LiDAR recorder coverage ends too early for '
                            'camera activity')

            imu_records = records['/imu/data']
            nav_records = records['/gnss/nav']
            rmc_records = records['/gnss/rmc']
            raw_records = records['/gnss/nav/raw']
            imu_stamps = [record['header_stamp_ns']
                          for record in imu_records]
            nav_stamps = [record['header_stamp_ns']
                          for record in nav_records]
            rmc_stamps = [record['header_stamp_ns']
                          for record in rmc_records]
            imu_rate = rate_from_stamps(imu_stamps)
            nav_rate = rate_from_stamps(nav_stamps)
            rmc_rate = rate_from_stamps(rmc_stamps)
            imu_max_gap = maximum_gap_s(imu_stamps)
            imu_gap_quality = imu_gap_quality_summary(imu_stamps)
            nav_max_gap = maximum_gap_s(nav_stamps)
            rmc_max_gap = maximum_gap_s(rmc_stamps)

            if not stamps_are_strictly_increasing(imu_stamps):
                errors.append('recorded HI14 source stamps are not strictly '
                              'increasing')
            if len(imu_stamps) < MIN_RATE_SAMPLE_COUNT:
                errors.append('too few HI14 messages for rate validation')
            elif not 495.0 <= imu_rate <= 505.0:
                errors.append('recorded HI14 rate %.3fHz outside '
                              '[495.000, 505.000]' % imu_rate)
            if imu_gap_quality['count']:
                warnings.append(
                    'recorded HI14 has %d forward source gap(s), estimated '
                    '%d missing sample(s); capture continued' %
                    (imu_gap_quality['count'],
                     imu_gap_quality['estimated_missing_samples']))
            if imu_crc_errors:
                warnings.append(
                    'HI14 discarded %d CRC-bad frame(s); capture continued' %
                    imu_crc_errors)

            if not stamps_are_strictly_increasing(nav_stamps):
                errors.append('recorded GNSS NAV source stamps are not '
                              'strictly increasing')
            if len(nav_stamps) < 10:
                errors.append('too few GNSS NAV messages for rate validation')
            elif not 4.0 <= nav_rate <= 6.0:
                errors.append('recorded GNSS NAV rate %.3fHz outside '
                              '[4.000, 6.000]' % nav_rate)
            if not stamps_are_strictly_increasing(rmc_stamps):
                errors.append('recorded GNSS RMC source stamps are not '
                              'strictly increasing')
            if len(rmc_stamps) < 5:
                errors.append('too few GNSS RMC messages for rate validation')
            elif not 0.5 <= rmc_rate <= 1.5:
                errors.append('recorded GNSS RMC rate %.3fHz outside '
                              '[0.500, 1.500]' % rmc_rate)

            for topic, topic_records in (
                    ('/gnss/nav', nav_records),
                    ('/gnss/rmc', rmc_records),
                    ('/gnss/nav/raw', raw_records)):
                sequences = [record['sequence'] for record in topic_records]
                if any(current != previous + 1
                       for previous, current in
                       zip(sequences, sequences[1:])):
                    errors.append('%s sequence is not contiguous' % topic)
                monotonic = [record['receive_monotonic_ns']
                             for record in topic_records]
                if not stamps_are_non_decreasing(monotonic):
                    errors.append('%s receive monotonic times moved '
                                  'backwards' % topic)

            position_counts = Counter()
            heading_flag_counts = Counter()
            position_names = {
                0: 'invalid', 1: 'single', 2: 'differential',
                4: 'narrow_int', 5: 'float', 7: 'other_fixed'}
            for record in nav_records:
                if (not record['source_time_valid']
                        or record['source_device'] != '/dev/gnss_nav'
                        or record['baud'] != 460800
                        or record['message_id'] != 0x0075
                        or len(record['raw_packet']) != 124
                        or record['raw_packet'][:6]
                        != b'\xaa\x44\xbd\x6c\x75\x00'):
                    errors.append('GNSS NAV record violates raw source '
                                  'identity contract')
                    break
                if abs(record['gps_sow_s']
                       - record['gps_week_time_raw'] * 0.001) > 1e-6:
                    errors.append('GNSS NAV GPS week-time scale differs '
                                  'from milliseconds')
                    break
                position = int(record['position_type'])
                if (position == 0
                        or record['position_name']
                        != position_names.get(position, 'unknown')
                        or record['satellites_used'] <= 0
                        or record['antenna_setup'] != 'dual_antenna'):
                    errors.append('GNSS NAV solution/dual-antenna evidence '
                                  'is invalid')
                    break
                if not 0.0 <= record['heading_deg'] < 360.0:
                    errors.append('GNSS NAV heading is outside [0,360)')
                    break
                source_receive_delta = abs(
                    record['receive_realtime_ns']
                    - record['header_stamp_ns'])
                recorder_receive_delta = abs(
                    record['receive_timestamp_ns']
                    - record['receive_realtime_ns'])
                if (source_receive_delta
                        > MAX_GNSS_SOURCE_RECEIVE_DELTA_NS
                        or recorder_receive_delta
                        > MAX_GNSS_SOURCE_RECEIVE_DELTA_NS):
                    errors.append('GNSS NAV source/receive/recorder time '
                                  'alignment exceeds 2s')
                    break
                position_counts[position] += 1
                heading_flag_counts[int(record['heading_flag_raw'])] += 1

            solution_status_counts = Counter()
            for record in rmc_records:
                if (not record['source_time_valid']
                        or record['source_device'] != '/dev/gnss_com2'
                        or record['baud'] != 115200
                        or not record['raw_sentence'].startswith(
                            ('$GNRMC,', '$GPRMC,'))
                        or not record['solution_status']
                        or record['solution_status'] == 'V'):
                    errors.append('GNSS RMC raw source/solution evidence '
                                  'is invalid')
                    break
                source_receive_delta = abs(
                    record['receive_realtime_ns']
                    - record['header_stamp_ns'])
                recorder_receive_delta = abs(
                    record['receive_timestamp_ns']
                    - record['receive_realtime_ns'])
                if (source_receive_delta
                        > MAX_GNSS_SOURCE_RECEIVE_DELTA_NS
                        or recorder_receive_delta
                        > MAX_GNSS_SOURCE_RECEIVE_DELTA_NS):
                    errors.append('GNSS RMC source/receive/recorder time '
                                  'alignment exceeds 2s')
                    break
                solution_status_counts[record['solution_status']] += 1

            raw_bytes = sum(record['data_length'] for record in raw_records)
            if any(record['source_device'] != '/dev/gnss_nav'
                   or record['baud'] != 460800 for record in raw_records):
                errors.append('GNSS NAV raw chunks have wrong source/baud')
            if raw_bytes < len(nav_records) * 124:
                errors.append('GNSS NAV raw byte evidence is shorter than '
                              'the decoded packet evidence')

            epoch_alignment_max_ns = 0
            for nav in nav_records:
                nearest = min(
                    rmc_records,
                    key=lambda item: abs(
                        item['receive_realtime_ns']
                        - nav['receive_realtime_ns']))
                receive_delta = abs(
                    nearest['receive_realtime_ns']
                    - nav['receive_realtime_ns'])
                if receive_delta > GNSS_RMC_COVERAGE_TOLERANCE_NS:
                    errors.append('GNSS NAV record has no nearby RMC epoch')
                    break
                source_delta = abs(
                    nearest['header_stamp_ns'] - nav['header_stamp_ns'])
                epoch_alignment_max_ns = max(
                    epoch_alignment_max_ns, source_delta)
                if source_delta > GNSS_EPOCH_ALIGNMENT_LIMIT_NS:
                    errors.append('GNSS NAV/RMC source epochs differ by '
                                  '%.3fs' % (source_delta / 1e9))
                    break

            sensor_quality = {
                'imu': {
                    'count': len(imu_records),
                    'rate_hz': imu_rate,
                    'maximum_source_gap_s': imu_max_gap,
                    'source_gap_count': imu_gap_quality['count'],
                    'estimated_missing_samples': (
                        imu_gap_quality['estimated_missing_samples']),
                    'crc_errors': imu_crc_errors,
                    'crc_discard_policy': 'drop_bad_frame_continue',
                    'serial_stale_basis': 'raw_serial_bytes',
                },
                'gnss_nav': {
                    'count': len(nav_records),
                    'rate_hz': nav_rate,
                    'maximum_source_gap_s': nav_max_gap,
                    'position_type_counts': dict(position_counts),
                    'heading_flag_raw_counts': dict(heading_flag_counts),
                    'antenna_setup': 'dual_antenna',
                    'crc_policy': (
                        'not_evaluated_by_operator_requirement'),
                },
                'gnss_rmc': {
                    'count': len(rmc_records),
                    'rate_hz': rmc_rate,
                    'maximum_source_gap_s': rmc_max_gap,
                    'solution_status_counts': dict(solution_status_counts),
                },
                'gnss_nav_raw': {
                    'chunk_count': len(raw_records),
                    'byte_count': raw_bytes,
                },
                'gnss_nav_rmc_maximum_source_epoch_delta_s': (
                    epoch_alignment_max_ns / 1e9),
            }

            if trigger_records:
                five_sensor_coverage = {'complete': True, 'topics': {}}
                coverage_contracts = (
                    ('/imu/data', imu_records,
                     IMU_COVERAGE_TOLERANCE_NS),
                    ('/gnss/nav', nav_records,
                     GNSS_NAV_COVERAGE_TOLERANCE_NS),
                    ('/gnss/nav/raw', raw_records,
                     GNSS_NAV_COVERAGE_TOLERANCE_NS),
                    ('/gnss/rmc', rmc_records,
                     GNSS_RMC_COVERAGE_TOLERANCE_NS),
                )
                for topic, topic_records, tolerance_ns in coverage_contracts:
                    first_ns = topic_records[0]['receive_timestamp_ns']
                    last_ns = topic_records[-1]['receive_timestamp_ns']
                    covered = (
                        first_ns <= camera_start_receive_ns + tolerance_ns
                        and last_ns >= camera_end_receive_ns - tolerance_ns)
                    five_sensor_coverage['topics'][topic] = {
                        'complete': covered,
                        'first_recorder_timestamp_ns': first_ns,
                        'last_recorder_timestamp_ns': last_ns,
                        'tolerance_s': tolerance_ns / 1e9,
                    }
                    if not covered:
                        five_sensor_coverage['complete'] = False
                        errors.append('%s recorder coverage does not span '
                                      'camera activity' % topic)

            diagnostic_names = {
                name for record in records['/diagnostics']
                for name in record['diagnostic_names']}
            for required_name in ('ct020_gpio_trigger',
                                  'ct020_camera_driver',
                                  'hi14_imu_driver',
                                  'autohar_gnss_receiver'):
                if not any(name.endswith(required_name)
                           for name in diagnostic_names):
                    errors.append(
                        'bag diagnostics do not contain %s' % required_name)
        except Exception as exc:
            database_inspection['fatal_error'] = str(exc)
            errors.append('bag database/timestamp validation failed: %s' %
                          exc)
    else:
        missing_bag_error = (
            'bag URI is required for fail-closed database validation')
        database_inspection['fatal_error'] = missing_bag_error
        errors.append(missing_bag_error)

    delivery_latency['outlier_details_truncated'] = (
        (delivery_latency['positive_over_limit_count']
         + delivery_latency['negative_over_limit_count'])
        > len(delivery_latency['outliers']))
    if delivery_latency['positive_over_limit_count']:
        warnings.append(
            'camera recorder delivery backlog exceeded %.6fs for %d records; '
            'data identity/completeness gates remain authoritative; inspect '
            'delivery_latency evidence' %
            (delivery_latency['threshold_ns'] / 1e9,
             delivery_latency['positive_over_limit_count']))

    guard_has_recoverable_gaps = bool(
        (camera_gap_quality and camera_gap_quality.get('count'))
        or unassociated_camera_frames
        or (lidar_gap_quality and lidar_gap_quality.get('count'))
        or (imu_gap_quality and imu_gap_quality.get('count'))
        or health_recoverable_imu_gaps
        or imu_crc_errors
        or health.get('runtime_annotations'))
    has_recoverable_gaps = bool(
        guard_has_recoverable_gaps
        or supervisor_runtime_annotations['count'])
    expected_health_quality = (
        'INVALID' if health.get('faults') else
        ('VALIDATED_WITH_GAPS'
         if guard_has_recoverable_gaps else 'VALIDATED'))
    if (health.get('quality_state') is not None
            and health.get('quality_state') != expected_health_quality):
        errors.append(
            'guard quality_state=%s differs from database-derived %s' %
            (health.get('quality_state'), expected_health_quality))
    report = {
        'valid': not errors,
        'quality_state': (
            'INVALID' if errors else
            ('VALIDATED_WITH_GAPS' if has_recoverable_gaps
             else 'VALIDATED')),
        'errors': errors,
        'warnings': warnings,
        'duration_s': duration_s,
        'total_messages': total_count,
        'topic_counts': counts,
        'sqlite_topic_counts': actual_topic_counts,
        'database_inspection': database_inspection,
        'camera_evidence_counts': camera_counts,
        'unassociated_camera_evidence_counts': unassociated_camera_counts,
        'lidar_stamp_rate_hz': lidar_rate,
        'lidar_maximum_stamp_gap_s': lidar_gap,
        'effective_lidar_maximum_gap_limit_s': effective_lidar_max_gap_s,
        'camera_trigger_stamp_rate_hz': measured_camera_rate,
        'camera_maximum_trigger_gap_s': camera_gap,
        'camera_minimum_trigger_gap_s': camera_min_gap,
        'camera_activity_duration_s': camera_activity_duration_s,
        'minimum_capture_duration_s': min_capture_duration_s,
        'maximum_header_recorder_delta_s': maximum_header_receive_delta_s,
        'camera_trigger_mapping': camera_trigger_mapping,
        'camera_unassociated_mapping': camera_unassociated_mapping,
        'association_timing': association_timing,
        'delivery_latency': delivery_latency,
        'camera_gap_quality': camera_gap_quality,
        'lidar_gap_quality': lidar_gap_quality,
        'imu_gap_quality': imu_gap_quality,
        'lidar_camera_recorder_coverage': lidar_camera_coverage,
        'five_sensor_recorder_coverage': five_sensor_coverage,
        'sensor_quality': sensor_quality,
        'database_files': database_files,
        'database_receive_bounds_ns': receive_bounds,
        'phc_health': phc_health,
        'supervisor_runtime_annotations': supervisor_runtime_annotations,
        'health': health,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--health', required=True)
    parser.add_argument('--bag-uri', required=True)
    parser.add_argument('--phc-health', required=True)
    parser.add_argument('--runtime-annotations')
    parser.add_argument('--report', required=True)
    parser.add_argument('--lidar-rate-min-hz', type=float, default=8.5)
    parser.add_argument('--lidar-rate-max-hz', type=float, default=11.5)
    parser.add_argument(
        '--lidar-max-gap-s', type=float, default=HARD_LIDAR_MAX_GAP_S)
    parser.add_argument('--camera-rate-hz', type=float, default=10.0)
    parser.add_argument('--min-capture-duration-s', type=float, default=10.0)
    args = parser.parse_args(argv)

    try:
        report = validate(
            args.metadata,
            args.health,
            bag_uri=args.bag_uri,
            lidar_rate_min_hz=args.lidar_rate_min_hz,
            lidar_rate_max_hz=args.lidar_rate_max_hz,
            lidar_max_gap_s=args.lidar_max_gap_s,
            camera_rate_hz=args.camera_rate_hz,
            min_capture_duration_s=args.min_capture_duration_s,
            phc_health_path=args.phc_health,
            runtime_annotations_path=args.runtime_annotations,
        )
    except Exception as exc:  # Keep the bag and make failure clear.
        report = {
            'valid': False,
            'errors': ['validator exception: %s' % exc],
            'warnings': [],
        }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2,
                  sort_keys=True)
        stream.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2,
                     sort_keys=True))
    return 0 if report.get('valid') else 2


if __name__ == '__main__':
    raise SystemExit(main())
