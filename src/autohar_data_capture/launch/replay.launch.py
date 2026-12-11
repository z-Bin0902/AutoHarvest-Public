# -*- coding: utf-8 -*-
"""One-command replay of the latest clean VALIDATED capture session."""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import stat

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


DEFAULT_CAPTURE_ROOT = 'auto'
PRIMARY_CAPTURE_ROOT = '/media/router/recording2/Lidar_Camera_Data'
LEGACY_CAPTURE_ROOTS = (
    '/data/Lidar_Camera_Data',
    '/media/router/Store/Lidar_Camera_Data',
)
FALLBACK_CAPTURE_ROOT = (
    '/home/router/Data/ws_AutoHar_v2.0/data/sync_capture')
DEFAULT_RATE = '0.5'
DEFAULT_START_OFFSET_S = '0.0'
REPLAY_DOMAIN_ID = '88'
SESSION_NAME_RE = re.compile(
    r'^(?P<stamp>\d{8}T\d{6}Z)_[A-Za-z0-9][A-Za-z0-9_.-]*$')
SAFE_BASENAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
SAFE_DATABASE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*\.db3$')
CAMERA_EVIDENCE_TOPICS = (
    '/camera/trigger_event',
    '/camera/image_raw',
    '/camera/camera_info',
    '/camera/frame_trigger_association',
)
UNASSOCIATED_CAMERA_EVIDENCE_TOPICS = (
    '/camera/unassociated_image_raw',
    '/camera/unassociated_camera_info',
)
ACCEPTED_MARKERS = ('VALIDATED', 'VALIDATED_WITH_GAPS')
PENDING_MARKER = 'VALIDATION_PENDING'
ACCEPTED_INVALID_MARKER_LINES = (
    'INVALID',
    'INVALID - inspect validation.json and logs; data preserved',
    'INVALID - shutdown result persistence failed; data preserved',
)
BUFFERED_DELIVERY_SEMANTICS = (
    'positive camera recorder latency is buffered delivery evidence; '
    'negative latency, source timing, identity and completeness remain '
    'fail-closed')


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('%s must be true or false' % name)


def _validate_view_mode(value):
    normalized = str(value).strip().lower()
    if normalized not in ('joint', 'lidar', 'camera', 'gnss'):
        raise ValueError('view_mode must be one of: joint, lidar, camera, gnss')
    return normalized


def _is_within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _regular_file(path):
    return path.is_file() and not path.is_symlink()


def _path_entry_exists(path):
    """Return true even for a dangling symlink marker."""
    return os.path.lexists(str(path))


def _load_object(path, name):
    if not _regular_file(path):
        raise ValueError('%s is missing or is not a regular file: %s' % (
            name, path))
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('%s is not valid JSON: %s' % (name, path)) from exc
    if not isinstance(value, dict):
        raise ValueError('%s must contain a JSON object: %s' % (name, path))
    return value


def _positive_integer(value):
    return type(value) is int and value > 0


def _nonnegative_integer(value):
    return type(value) is int and value >= 0


def _recorder_timing_is_replayable(detail, delivery_latency):
    if not isinstance(detail, dict):
        return False
    over_limit_count = detail.get('over_limit_count')
    if not _nonnegative_integer(over_limit_count):
        return False

    positive_count = detail.get('positive_over_limit_count')
    negative_count = detail.get('negative_over_limit_count')
    if over_limit_count == 0:
        if positive_count is None and negative_count is None:
            return True
        return (
            _nonnegative_integer(positive_count) and
            _nonnegative_integer(negative_count) and
            positive_count == 0 and negative_count == 0)

    if (not _nonnegative_integer(positive_count) or
            not _nonnegative_integer(negative_count) or
            positive_count + negative_count != over_limit_count or
            negative_count != 0):
        return False

    if not isinstance(delivery_latency, dict):
        return False
    delivery_positive_count = delivery_latency.get(
        'positive_over_limit_count')
    delivery_negative_count = delivery_latency.get(
        'negative_over_limit_count')
    threshold_ns = detail.get('threshold_ns')
    return (
        delivery_latency.get('semantics') == BUFFERED_DELIVERY_SEMANTICS and
        _positive_integer(threshold_ns) and
        delivery_latency.get('threshold_ns') == threshold_ns and
        _nonnegative_integer(delivery_positive_count) and
        _nonnegative_integer(delivery_negative_count) and
        delivery_positive_count >= positive_count and
        delivery_negative_count == 0)


def _validate_report_contract(
        session, validation, health, databases, quality_state):
    if (health.get('schema_version') not in (2, 3, 6) or
            health.get('capture_started') is not True or
            health.get('terminal') is not True or
            health.get('clean_shutdown') is not True or
            health.get('faults') != []):
        raise ValueError('health.json is not terminal and clean: %s' % session)
    if (validation.get('quality_state', 'VALIDATED') != quality_state or
            health.get('quality_state', 'VALIDATED') != quality_state):
        raise ValueError('quality state does not match marker: %s' % session)
    if validation.get('health') != health:
        raise ValueError(
            'validation.json health does not match health.json: %s' % session)

    inspection = validation.get('database_inspection')
    if (not isinstance(inspection, dict) or
            inspection.get('complete') is not True or
            inspection.get('inventory_complete') is not True or
            inspection.get('record_scan_complete') is not True or
            inspection.get('fatal_error') is not None or
            inspection.get('record_error_count') != 0 or
            inspection.get('failed_topic_counts') != {}):
        raise ValueError(
            'database inspection is incomplete or has errors: %s' % session)

    reported_files = validation.get('database_files')
    if not isinstance(reported_files, list) or not reported_files:
        raise ValueError('database file inventory is empty: %s' % session)
    actual_files = {path.name: path for path in databases}
    reported_names = set()
    total_messages = 0
    aggregate_topic_counts = {}
    for item in reported_files:
        if not isinstance(item, dict):
            raise ValueError('database file inventory is malformed: %s' % session)
        relative = item.get('relative_path')
        if (not isinstance(relative, str) or
                not SAFE_DATABASE_RE.fullmatch(relative) or
                Path(relative).name != relative or
                relative in reported_names):
            raise ValueError('database filename is unsafe or duplicate: %s' % session)
        reported_names.add(relative)
        path = actual_files.get(relative)
        if path is None:
            raise ValueError('reported database file is missing: %s' % relative)
        size = item.get('size_bytes')
        messages = item.get('message_count')
        if (not _positive_integer(size) or size != path.stat().st_size or
                not _positive_integer(messages)):
            raise ValueError(
                'database size or message count is invalid: %s' % relative)
        topic_counts = item.get('topic_counts')
        if (not isinstance(topic_counts, dict) or
                any(not isinstance(topic, str) or type(count) is not int or
                    count < 0 for topic, count in topic_counts.items()) or
                sum(topic_counts.values()) != messages):
            raise ValueError(
                'database topic counts are inconsistent: %s' % relative)
        for topic, count in topic_counts.items():
            aggregate_topic_counts[topic] = (
                aggregate_topic_counts.get(topic, 0) + count)
        total_messages += messages
    if reported_names != set(actual_files):
        raise ValueError('database inventory does not match rosbag2: %s' % session)
    if (validation.get('total_messages') != total_messages or
            total_messages <= 0):
        raise ValueError('total message count is inconsistent: %s' % session)

    counts = validation.get('camera_evidence_counts')
    if not isinstance(counts, dict) or set(counts) != set(CAMERA_EVIDENCE_TOPICS):
        raise ValueError('camera evidence counts are incomplete: %s' % session)
    trigger_count = counts.get('/camera/trigger_event')
    association_count = counts.get('/camera/frame_trigger_association')
    image_count = counts.get('/camera/image_raw')
    info_count = counts.get('/camera/camera_info')
    association_gap_count = int(
        health.get('recoverable_camera_gaps', 0))
    schedule_gap_count = int(
        health.get('recoverable_camera_schedule_gaps', 0))
    unassociated_frame_count = int(
        health.get('unassociated_camera_frames', 0))
    total_camera_gap_count = association_gap_count + schedule_gap_count
    total_camera_issue_count = (
        total_camera_gap_count + unassociated_frame_count)
    unassociated_counts = validation.get(
        'unassociated_camera_evidence_counts', {})
    if not isinstance(unassociated_counts, dict):
        raise ValueError(
            'unassociated camera evidence counts are invalid: %s' % session)
    unassociated_image_count = unassociated_counts.get(
        '/camera/unassociated_image_raw', 0)
    unassociated_info_count = unassociated_counts.get(
        '/camera/unassociated_camera_info', 0)
    if (any(not _positive_integer(value) for value in (
            trigger_count, association_count, image_count, info_count)) or
            any(not _nonnegative_integer(value) for value in (
                unassociated_frame_count, unassociated_image_count,
                unassociated_info_count)) or
            association_count != trigger_count + unassociated_frame_count or
            image_count != info_count or
            trigger_count != image_count + association_gap_count or
            unassociated_image_count != unassociated_frame_count or
            unassociated_info_count != unassociated_frame_count):
        raise ValueError(
            'camera evidence counts violate bounded-gap accounting: %s' %
            session)

    sqlite_counts = validation.get('sqlite_topic_counts')
    if (not isinstance(sqlite_counts, dict) or
            any(type(value) is not int or value < 0
                for value in sqlite_counts.values()) or
            sum(sqlite_counts.values()) != total_messages or
            {topic: count for topic, count in sqlite_counts.items() if count}
            != {topic: count for topic, count
                in aggregate_topic_counts.items() if count} or
            any(sqlite_counts.get(topic) != counts.get(topic)
                for topic in CAMERA_EVIDENCE_TOPICS) or
            any(sqlite_counts.get(topic, 0)
                != unassociated_counts.get(topic, 0)
                for topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS) or
            not _positive_integer(sqlite_counts.get('/iv_points'))):
        raise ValueError('sqlite topic counts are incomplete: %s' % session)

    timing = validation.get('association_timing')
    if (not isinstance(timing, dict) or
            timing.get('complete') is not True or
            timing.get('parsed_count') != association_count or
            timing.get('sqlite_count') != association_count):
        raise ValueError('association timing is incomplete: %s' % session)
    source_timing = timing.get('source_header_to_receive')
    if (not isinstance(source_timing, dict) or
            not _nonnegative_integer(source_timing.get('over_limit_count')) or
            source_timing.get('over_limit_count') != 0):
        raise ValueError(
            'association source timing exceeds its contract: %s' % session)
    if not _recorder_timing_is_replayable(
            timing.get('receive_to_recorder_ingest'),
            validation.get('delivery_latency')):
        raise ValueError(
            'association recorder timing violates its contract: %s' % session)

    mapping = validation.get('camera_trigger_mapping')
    if not isinstance(mapping, dict):
        raise ValueError('camera trigger mapping is missing: %s' % session)
    for topic in ('/camera/image_raw', '/camera/camera_info'):
        detail = mapping.get(topic)
        if (not isinstance(detail, dict) or
                detail.get('complete') is not True or
                detail.get('missing_count') != 0 or
                detail.get('extra_count') != 0 or
                detail.get('duplicate_count') != 0 or
                detail.get('expected_count') != image_count or
                detail.get('observed_count') != image_count):
            raise ValueError('camera mapping is incomplete: %s' % session)

    if unassociated_frame_count:
        unassociated_mapping = validation.get('camera_unassociated_mapping')
        if not isinstance(unassociated_mapping, dict):
            raise ValueError(
                'unassociated camera mapping is missing: %s' % session)
        for topic in UNASSOCIATED_CAMERA_EVIDENCE_TOPICS:
            detail = unassociated_mapping.get(topic)
            if (not isinstance(detail, dict) or
                    detail.get('complete') is not True or
                    detail.get('missing_count') != 0 or
                    detail.get('extra_count') != 0 or
                    detail.get('duplicate_count') != 0 or
                    detail.get('expected_count')
                    != unassociated_frame_count or
                    detail.get('observed_count')
                    != unassociated_frame_count):
                raise ValueError(
                    'unassociated camera mapping is incomplete: %s' % session)

    camera_quality = validation.get('camera_gap_quality')
    lidar_quality = validation.get('lidar_gap_quality')
    lidar_gap_count = int(health.get('recoverable_lidar_gaps', 0))
    if quality_state == 'VALIDATED_WITH_GAPS':
        if (health.get('schema_version') not in (3, 6) or
                not isinstance(camera_quality, dict) or
                not isinstance(lidar_quality, dict) or
                camera_quality.get('within_budget') is not True or
                lidar_quality.get('within_budget') is not True or
                camera_quality.get('count') != total_camera_gap_count or
                camera_quality.get('association_count',
                                   association_gap_count)
                != association_gap_count or
                camera_quality.get('schedule_count', schedule_gap_count)
                != schedule_gap_count or
                lidar_quality.get('count') != lidar_gap_count or
                total_camera_issue_count + lidar_gap_count <= 0):
            raise ValueError(
                'bounded-gap quality evidence is incomplete: %s' % session)
    elif total_camera_issue_count or lidar_gap_count:
        raise ValueError(
            'clean VALIDATED session reports recoverable gaps: %s' % session)

    coverage = validation.get('lidar_camera_recorder_coverage')
    if not isinstance(coverage, dict) or coverage.get('complete') is not True:
        raise ValueError('LiDAR/camera recorder coverage is incomplete: %s' % session)

    if health.get('schema_version') == 6:
        required = ('/imu/data', '/gnss/rmc', '/gnss/nav', '/gnss/nav/raw')
        if (health.get('aux_sensors_ready') is not True
                or health.get('gnss_antenna_setup') != 'dual_antenna'
                or any(not _positive_integer(sqlite_counts.get(topic))
                       for topic in required)):
            raise ValueError(
                'schema-6 HI14/GNSS health or topic evidence is incomplete: %s'
                % session)
        five_sensor = validation.get('five_sensor_recorder_coverage')
        sensor_quality = validation.get('sensor_quality')
        if (not isinstance(five_sensor, dict)
                or five_sensor.get('complete') is not True
                or not isinstance(sensor_quality, dict)
                or not isinstance(sensor_quality.get('imu'), dict)
                or not isinstance(sensor_quality.get('gnss_nav'), dict)
                or not isinstance(sensor_quality.get('gnss_rmc'), dict)
                or sensor_quality['gnss_nav'].get('antenna_setup')
                != 'dual_antenna'
                or sensor_quality['gnss_nav'].get('crc_policy')
                != 'not_evaluated_by_operator_requirement'):
            raise ValueError(
                'schema-6 five-sensor validation evidence is incomplete: %s'
                % session)


def _validate_clean_session(value, expected_root=None):
    session = Path(value)
    if session.is_symlink():
        raise ValueError('session directory must not be a symlink: %s' % session)
    try:
        session = session.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError('session directory does not exist: %s' % value) from exc
    if not session.is_dir():
        raise ValueError('session is not a directory: %s' % session)
    if expected_root is not None:
        root = Path(expected_root).resolve(strict=True)
        if session.parent != root or not _is_within(session, root):
            raise ValueError(
                'session is not a direct child of capture_root: %s' % session)

    claimed_markers = [
        name for name in ACCEPTED_MARKERS
        if _path_entry_exists(session / name)]
    regular_markers = [
        name for name in claimed_markers
        if _regular_file(session / name)]
    if len(claimed_markers) != 1 or len(regular_markers) != 1:
        raise ValueError(
            'session must have exactly one regular validated marker: %s' %
            session)
    quality_state = regular_markers[0]
    validated = session / quality_state
    if validated.read_text(encoding='utf-8').strip() != quality_state:
        raise ValueError('%s marker content is invalid: %s' %
                         (quality_state, session))
    conflicting = [
        name for name in ('INVALID', 'ABORTED', PENDING_MARKER)
        if _path_entry_exists(session / name)
    ]
    if conflicting:
        raise ValueError(
            'session has conflicting marker(s): %s' % ', '.join(conflicting))

    validation = _load_object(session / 'validation.json', 'validation.json')
    if validation.get('valid') is not True or validation.get('errors') != []:
        raise ValueError('validation.json is not clean and valid: %s' % session)
    health = _load_object(session / 'health.json', 'health.json')

    bag = session / 'rosbag2'
    if bag.is_symlink() or not bag.is_dir():
        raise ValueError('rosbag2 must be a real directory: %s' % bag)
    metadata = bag / 'metadata.yaml'
    if not _regular_file(metadata) or metadata.stat().st_size <= 0:
        raise ValueError('rosbag2 metadata.yaml is missing or linked: %s' % bag)
    databases = sorted(bag.glob('*.db3'))
    if (not databases or
            any(not _regular_file(path) or path.stat().st_size <= 0
                for path in databases)):
        raise ValueError('rosbag2 has no regular sqlite3 database: %s' % bag)
    for path in (validated, session / 'validation.json',
                 session / 'health.json', metadata, *databases):
        if not _is_within(path.resolve(strict=True), session):
            raise ValueError('session evidence escapes its directory: %s' % path)
    _validate_report_contract(
        session, validation, health, databases, quality_state)
    return session


def _validate_invalid_diagnostic_session(value, expected_root=None):
    session = Path(value)
    if session.is_symlink():
        raise ValueError('session directory must not be a symlink: %s' % session)
    try:
        session = session.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError('session directory does not exist: %s' % value) from exc
    if not session.is_dir():
        raise ValueError('session is not a directory: %s' % session)
    if expected_root is not None:
        root = Path(expected_root).resolve(strict=True)
        if session.parent != root or not _is_within(session, root):
            raise ValueError(
                'session is not a direct child of capture_root: %s' % session)

    all_markers = (
        *ACCEPTED_MARKERS, 'INVALID', 'ABORTED', PENDING_MARKER)
    claimed = [
        name for name in all_markers
        if _path_entry_exists(session / name)]
    marker = session / 'INVALID'
    if claimed != ['INVALID'] or not _regular_file(marker):
        raise ValueError(
            'diagnostic replay requires exactly one regular INVALID marker: %s'
            % session)
    if marker.stat().st_size > 4096:
        raise ValueError('INVALID marker content is invalid: %s' % session)
    try:
        marker_lines = marker.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            'INVALID marker content is unreadable: %s' % session) from exc
    if (len(marker_lines) != 1 or
            marker_lines[0] not in ACCEPTED_INVALID_MARKER_LINES):
        raise ValueError('INVALID marker content is invalid: %s' % session)

    bag = session / 'rosbag2'
    if bag.is_symlink() or not bag.is_dir():
        raise ValueError('rosbag2 must be a real directory: %s' % bag)
    metadata = bag / 'metadata.yaml'
    if not _regular_file(metadata) or metadata.stat().st_size <= 0:
        raise ValueError('rosbag2 metadata.yaml is missing or linked: %s' % bag)
    databases = sorted(bag.glob('*.db3'))
    if (not databases or
            any(not _regular_file(path) or path.stat().st_size <= 0
                for path in databases)):
        raise ValueError('rosbag2 has no regular sqlite3 database: %s' % bag)
    for path in (marker, metadata, *databases):
        if not _is_within(path.resolve(strict=True), session):
            raise ValueError('session evidence escapes its directory: %s' % path)
    return session


def _session_timestamp(name):
    match = SESSION_NAME_RE.fullmatch(name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group('stamp'), '%Y%m%dT%H%M%SZ')
    except ValueError:
        return None


def _checked_directory(path, label, missing_ok=False):
    path = Path(path)
    lexical = Path(os.path.abspath(str(path)))
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if missing_ok:
            return None
        raise ValueError('%s does not exist: %s' % (label, path))
    except OSError as exc:
        raise ValueError('%s cannot be inspected: %s' % (label, path)) from exc
    if stat.S_ISLNK(mode):
        raise ValueError('%s must not be a symlink: %s' % (label, path))
    if not stat.S_ISDIR(mode):
        raise ValueError('%s is not a directory: %s' % (label, path))
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError('%s cannot be resolved: %s' % (label, path)) from exc
    if resolved != lexical:
        raise ValueError('%s must not traverse symbolic links: %s' % (
            label, path))
    return resolved


def _external_is_distinct_filesystem(path):
    try:
        return path.stat().st_dev != Path('/').stat().st_dev
    except OSError as exc:
        raise ValueError(
            'external capture root filesystem cannot be inspected: %s' %
            path) from exc


def _discover_auto_roots(primary=None, fallback=None,
                         external_probe=None, legacy_roots=None):
    # Custom roots are isolated (including tests); production auto discovery
    # also reads historical disks without changing any session or marker.
    if legacy_roots is None:
        legacy_roots = (
            LEGACY_CAPTURE_ROOTS if primary is None and fallback is None else ())
    primary = PRIMARY_CAPTURE_ROOT if primary is None else primary
    fallback = FALLBACK_CAPTURE_ROOT if fallback is None else fallback
    probe = external_probe or _external_is_distinct_filesystem
    roots = []
    warnings = []
    for root_path in (primary, *legacy_roots):
        external_root = _checked_directory(
            root_path, 'external capture root', missing_ok=True)
        if external_root is None:
            warnings.append(
                'WARNING - external replay root is absent and was skipped: %s' %
                root_path)
        elif not probe(external_root):
            warnings.append(
                'WARNING - external replay root is not on a distinct mounted disk '
                'and was skipped: %s' % external_root)
        elif external_root not in roots:
            roots.append(external_root)

    fallback_root = _checked_directory(
        fallback, 'workspace fallback root', missing_ok=True)
    if fallback_root is None:
        warnings.append(
            'WARNING - workspace replay root is absent and was skipped: %s' %
            fallback)
    elif fallback_root not in roots:
        roots.append(fallback_root)
    if not roots:
        raise ValueError('no usable automatic replay root exists')
    return roots, warnings


def _marker_claim_exists(entry):
    for name in ACCEPTED_MARKERS:
        marker = entry / name
        try:
            marker.lstat()
            return True
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(
                'validated marker cannot be inspected: %s' % marker) from exc
    return False


def _scan_auto_root(root):
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        raise ValueError('capture root cannot be scanned: %s' % root) from exc
    stamped = []
    claimed = []
    for entry in entries:
        stamp = _session_timestamp(entry.name)
        if stamp is None:
            continue
        try:
            mode = entry.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(
                'session entry cannot be inspected: %s' % entry) from exc
        stamped.append((stamp, entry.name, entry))
        if (stat.S_ISDIR(mode) and not stat.S_ISLNK(mode) and
                _marker_claim_exists(entry)):
            claimed.append((stamp, entry.name, entry))
    return stamped, claimed


def _resolve_across_roots(value, roots):
    roots = [Path(root).resolve(strict=True) for root in roots]
    requested = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if requested.lower() == 'latest':
        stamped = []
        claimed = []
        for root in roots:
            root_stamped, root_claimed = _scan_auto_root(root)
            stamped.extend(root_stamped)
            claimed.extend(root_claimed)
        if not claimed:
            raise ValueError(
                'no VALIDATED session exists under automatic replay roots')
        newest_stamp = max(item[0] for item in claimed)
        same_stamp = [item for item in claimed if item[0] == newest_stamp]
        if len(same_stamp) != 1:
            raise ValueError(
                'latest VALIDATED timestamp is ambiguous across replay roots')
        selected_entry = same_stamp[0][2]
        selected = _validate_clean_session(
            selected_entry, expected_root=selected_entry.parent)
        skipped = [
            (stamp, '%s [%s]' % (name, entry.parent),
             _classify_skipped(entry))
            for stamp, name, entry in sorted(
                stamped, key=lambda item: (item[0], item[1]), reverse=True)
            if stamp > newest_stamp
        ]
        return selected, skipped

    candidate = Path(requested)
    if not candidate.is_absolute():
        if not SAFE_BASENAME_RE.fullmatch(requested):
            raise ValueError(
                'session must be latest, a safe basename or an absolute path')
        matches = []
        for root in roots:
            entry = root / requested
            try:
                entry.lstat()
                matches.append(entry)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ValueError(
                    'session entry cannot be inspected: %s' % entry) from exc
        if not matches:
            raise ValueError(
                'session does not exist under automatic replay roots: %s' %
                requested)
        if len(matches) != 1:
            raise ValueError(
                'session basename is ambiguous across replay roots: %s' %
                requested)
        return _validate_clean_session(
            matches[0], expected_root=matches[0].parent), []

    try:
        parent = candidate.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            'absolute session parent does not exist: %s' % candidate) from exc
    if parent not in roots:
        raise ValueError(
            'absolute session is not under an automatic replay root: %s' %
            candidate)
    return _validate_clean_session(candidate, expected_root=parent), []


def _resolve_requested_session_details(value, capture_root,
                                       primary=None, fallback=None,
                                       external_probe=None):
    requested_root = str(capture_root).strip()
    if requested_root.lower() != 'auto':
        selected, skipped = _resolve_session_details(value, requested_root)
        return selected, skipped, []
    roots, root_warnings = _discover_auto_roots(
        primary, fallback, external_probe=external_probe)
    selected, skipped = _resolve_across_roots(value, roots)
    return selected, skipped, root_warnings


def _resolve_invalid_diagnostic_session(
        value, capture_root, primary=None,
        fallback=None, external_probe=None):
    requested = os.path.expandvars(os.path.expanduser(str(value).strip()))
    candidate = Path(requested)
    if not requested or requested.lower() == 'latest' or not candidate.is_absolute():
        raise ValueError(
            'INVALID diagnostic replay requires an explicit absolute session path')

    requested_root = str(capture_root).strip()
    if requested_root.lower() == 'auto':
        roots, warnings = _discover_auto_roots(
            primary, fallback, external_probe=external_probe)
    else:
        root_value = os.path.expandvars(os.path.expanduser(requested_root))
        roots = [_checked_directory(root_value, 'capture root')]
        warnings = []
    try:
        parent = candidate.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            'absolute session parent does not exist: %s' % candidate) from exc
    if parent not in roots:
        raise ValueError(
            'absolute INVALID session is not under the selected replay root: %s'
            % candidate)
    session = _validate_invalid_diagnostic_session(
        candidate, expected_root=parent)
    return session, [], warnings


def _classify_skipped(entry):
    if entry.is_symlink() or not entry.is_dir():
        return 'symlink-or-malformed'
    if _path_entry_exists(entry / PENDING_MARKER):
        return PENDING_MARKER
    if _path_entry_exists(entry / 'INVALID'):
        return 'INVALID'
    if _path_entry_exists(entry / 'ABORTED'):
        return 'ABORTED'
    if not any(_path_entry_exists(entry / name)
               for name in ACCEPTED_MARKERS):
        return 'unmarked'
    return 'invalid-validated-marker'


def _resolve_session_details(value, capture_root):
    raw_root = os.path.expandvars(os.path.expanduser(str(capture_root).strip()))
    root_path = Path(raw_root)
    if not root_path.is_absolute():
        raise ValueError('capture_root must be an absolute directory')
    if root_path.is_symlink():
        raise ValueError('capture_root must not be a symlink: %s' % root_path)
    try:
        root = root_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError('capture_root does not exist: %s' % root_path) from exc
    if not root.is_dir():
        raise ValueError('capture_root is not a directory: %s' % root)

    requested = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if requested.lower() == 'latest':
        claimed = []
        stamped = []
        for entry in root.iterdir():
            stamp = _session_timestamp(entry.name)
            if stamp is not None:
                stamped.append((stamp, entry.name, entry))
            if (stamp is not None and entry.is_dir() and
                    not entry.is_symlink() and
                    _marker_claim_exists(entry)):
                claimed.append((stamp, entry.name, entry))
        if not claimed:
            raise ValueError('no VALIDATED session exists under %s' % root)
        claimed.sort(reverse=True)
        newest_stamp = claimed[0][0]
        same_stamp = [item for item in claimed if item[0] == newest_stamp]
        if len(same_stamp) != 1:
            raise ValueError(
                'latest VALIDATED timestamp is ambiguous under %s' % root)
        selected = _validate_clean_session(
            claimed[0][2], expected_root=root)
        skipped = [
            (stamp, name, _classify_skipped(entry))
            for stamp, name, entry in sorted(stamped, reverse=True)
            if stamp > newest_stamp
        ]
        return selected, skipped

    candidate = Path(requested)
    if not candidate.is_absolute():
        if not SAFE_BASENAME_RE.fullmatch(requested):
            raise ValueError(
                'session must be latest, a safe basename or an absolute path')
        candidate = root / requested
        return _validate_clean_session(candidate, expected_root=root), []
    return _validate_clean_session(candidate, expected_root=root), []


def _resolve_session(value, capture_root):
    return _resolve_session_details(value, capture_root)[0]


def _format_skipped_warning(session, skipped):
    if not skipped:
        return None
    selected_stamp = _session_timestamp(session.name)
    if selected_stamp is None:
        return (
            'WARNING - replay selected %s, but newer timestamped session(s) '
            'were skipped; explicit session names without a UTC prefix do not '
            'support an age comparison' % session.name)
    newest_stamp = skipped[0][0]
    delta_s = int((newest_stamp - selected_stamp).total_seconds())
    shown = ', '.join(
        '%s(%s)' % (name, category)
        for _, name, category in skipped[:5])
    remaining = len(skipped) - min(5, len(skipped))
    suffix = '' if remaining == 0 else ', +%d more' % remaining
    return (
        'WARNING - replay selected %s, but %d newer session(s) were skipped; '
        'newest is %s (%d s newer): %s%s' % (
            session.name, len(skipped), skipped[0][1], delta_s,
            shown, suffix))


def _backend_arguments(
        session, rate, start_offset_s, loop, gui,
        require_validated=True, view_mode='joint',
        gnss_max_path_points='5000'):
    view_mode = _validate_view_mode(view_mode)
    return {
        'bag_path': str(session),
        'require_validated': 'true' if require_validated else 'false',
        'rate': str(rate),
        'start_offset_s': str(start_offset_s),
        'loop': 'true' if loop else 'false',
        'show_rviz': 'true' if gui and view_mode != 'camera' else 'false',
        'show_rqt': 'true' if gui and view_mode == 'camera' else 'false',
        'domain_id': REPLAY_DOMAIN_ID,
        'view_mode': view_mode,
        'gnss_max_path_points': str(gnss_max_path_points),
    }


def _setup(context, *args, **kwargs):
    del args, kwargs
    allow_invalid = _parse_bool(
        LaunchConfiguration('allow_invalid_diagnostic').perform(context),
        'allow_invalid_diagnostic')
    session_value = LaunchConfiguration('session').perform(context)
    capture_root = LaunchConfiguration('capture_root').perform(context)
    if allow_invalid:
        session, skipped, root_warnings = _resolve_invalid_diagnostic_session(
            session_value, capture_root)
    else:
        session, skipped, root_warnings = _resolve_requested_session_details(
            session_value, capture_root)
    gui = _parse_bool(LaunchConfiguration('gui').perform(context), 'gui')
    if gui and not os.environ.get('DISPLAY'):
        raise RuntimeError(
            'replay GUI requires a desktop DISPLAY; set gui:=false for headless')
    loop = _parse_bool(
        LaunchConfiguration('loop').perform(context), 'loop')
    view_mode = _validate_view_mode(
        LaunchConfiguration('view_mode').perform(context))
    share = Path(get_package_share_directory('hikrobot_ct020_driver'))
    backend = share / 'launch' / 'ct020_lidar_replay.launch.py'
    if not backend.is_file():
        raise RuntimeError('replay backend launch is missing: %s' % backend)
    arguments = _backend_arguments(
        session,
        LaunchConfiguration('rate').perform(context),
        LaunchConfiguration('start_offset_s').perform(context),
        loop,
        gui,
        require_validated=not allow_invalid,
        view_mode=view_mode,
        gnss_max_path_points=LaunchConfiguration(
            'gnss_max_path_points').perform(context),
    )
    actions = [LogInfo(msg=warning) for warning in root_warnings]
    if allow_invalid:
        actions.append(LogInfo(msg=(
            'WARNING - INVALID DIAGNOSTIC ONLY; replay does not change the '
            'marker or make the session valid: %s' % session)))
    else:
        actions.append(
            LogInfo(msg='AutoHar replay selected clean session: %s' % session))
    warning = _format_skipped_warning(session, skipped)
    if warning:
        actions.append(LogInfo(msg=warning))
    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(backend.resolve())),
            launch_arguments=arguments.items(),
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'session',
            default_value='latest',
            description=(
                'latest, a session basename under capture_root, or an '
                'absolute clean VALIDATED session directory.')),
        DeclareLaunchArgument(
            'capture_root',
            default_value=DEFAULT_CAPTURE_ROOT,
            description=(
                'auto searches recording2, historical /data and Store disks, '
                'and the workspace fallback together; '
                'an explicit absolute root restricts replay to that root.')),
        DeclareLaunchArgument(
            'allow_invalid_diagnostic',
            default_value='false',
            description=(
                'Explicitly replay one absolute INVALID session for read-only '
                'diagnosis; never treats it as validated.')),
        DeclareLaunchArgument(
            'rate',
            default_value=DEFAULT_RATE,
            description='Finite positive playback multiplier, including 5.0.'),
        DeclareLaunchArgument(
            'start_offset_s',
            default_value=DEFAULT_START_OFFSET_S),
        DeclareLaunchArgument(
            'loop',
            default_value='false'),
        DeclareLaunchArgument(
            'gui',
            default_value='true'),
        DeclareLaunchArgument(
            'view_mode',
            default_value='joint',
            description=(
                'joint keeps the existing combined replay; lidar shows only '
                '/iv_points; camera shows only the debayered camera image; '
                'gnss shows only the /gnss/nav ENU track.')),
        DeclareLaunchArgument(
            'gnss_max_path_points',
            default_value='5000',
            description='Maximum retained GNSS path points.'),
        OpaqueFunction(function=_setup),
    ])
