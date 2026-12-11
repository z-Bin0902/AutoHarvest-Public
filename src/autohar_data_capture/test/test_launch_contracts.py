import importlib.util
import json
from pathlib import Path

import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription


PACKAGE_ROOT = Path(__file__).parents[1]


def _load_launch(name):
    path = PACKAGE_ROOT / 'launch' / name
    spec = importlib.util.spec_from_file_location(
        'autohar_' + name.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAPTURE = _load_launch('capture.launch.py')
LIVE = _load_launch('live_view.launch.py')
REPLAY = _load_launch('replay.launch.py')


def _make_session(root, name, marker='VALIDATED', clean=True,
                  schedule_gap_count=0, unassociated_frame_count=0):
    session = root / name
    bag = session / 'rosbag2'
    bag.mkdir(parents=True)
    (bag / 'metadata.yaml').write_text(
        'rosbag2_bagfile_information:\n  version: 5\n', encoding='utf-8')
    database_bytes = b'sqlite-placeholder'
    database = bag / 'rosbag2_0.db3'
    database.write_bytes(database_bytes)
    if marker:
        (session / marker).write_text(marker + '\n', encoding='utf-8')
    association_gap_count = (
        1 if (marker == 'VALIDATED_WITH_GAPS'
              and not schedule_gap_count
              and not unassociated_frame_count) else 0)
    total_camera_gap_count = association_gap_count + schedule_gap_count
    quality_state = marker if marker in REPLAY.ACCEPTED_MARKERS else 'VALIDATED'
    health = {
        'schema_version': (
            6 if unassociated_frame_count else
            (3 if total_camera_gap_count else 2)),
        'capture_started': clean,
        'terminal': clean,
        'clean_shutdown': clean,
        'faults': [] if clean else ['failure'],
        'quality_state': quality_state,
        'recoverable_camera_gaps': association_gap_count,
        'recoverable_camera_schedule_gaps': schedule_gap_count,
        'recoverable_camera_total_gaps': (
            total_camera_gap_count + unassociated_frame_count),
        'unassociated_camera_frames': unassociated_frame_count,
        'recoverable_lidar_gaps': 0,
    }
    count = 10
    camera_counts = {
        '/camera/trigger_event': count,
        '/camera/frame_trigger_association': (
            count + unassociated_frame_count),
        '/camera/image_raw': count - association_gap_count,
        '/camera/camera_info': count - association_gap_count,
    }
    unassociated_counts = {
        '/camera/unassociated_image_raw': unassociated_frame_count,
        '/camera/unassociated_camera_info': unassociated_frame_count,
    }
    sqlite_counts = dict(camera_counts)
    sqlite_counts.update(unassociated_counts)
    if unassociated_frame_count:
        health.update({
            'aux_sensors_ready': True,
            'gnss_antenna_setup': 'dual_antenna',
        })
        sqlite_counts.update({
            '/imu/data': 2,
            '/gnss/rmc': 1,
            '/gnss/nav': 2,
            '/gnss/nav/raw': 2,
        })
    sqlite_counts['/iv_points'] = 2
    total_messages = sum(sqlite_counts.values())
    validation = {
        'valid': clean,
        'quality_state': quality_state,
        'errors': [] if clean else ['failure'],
        'health': health,
        'database_inspection': {
            'complete': True,
            'inventory_complete': True,
            'record_scan_complete': True,
            'fatal_error': None,
            'record_error_count': 0,
            'failed_topic_counts': {},
        },
        'database_files': [{
            'relative_path': database.name,
            'size_bytes': len(database_bytes),
            'message_count': total_messages,
            'topic_counts': sqlite_counts,
        }],
        'total_messages': total_messages,
        'camera_evidence_counts': camera_counts,
        'unassociated_camera_evidence_counts': unassociated_counts,
        'sqlite_topic_counts': sqlite_counts,
        'association_timing': {
            'complete': True,
            'parsed_count': count + unassociated_frame_count,
            'sqlite_count': count + unassociated_frame_count,
            'source_header_to_receive': {'over_limit_count': 0},
            'receive_to_recorder_ingest': {'over_limit_count': 0},
        },
        'camera_trigger_mapping': {
            topic: {
                'complete': True,
                'missing_count': 0,
                'extra_count': 0,
                'duplicate_count': 0,
                'expected_count': count - association_gap_count,
                'observed_count': count - association_gap_count,
            }
            for topic in ('/camera/image_raw', '/camera/camera_info')
        },
        'camera_unassociated_mapping': {
            topic: {
                'complete': True,
                'missing_count': 0,
                'extra_count': 0,
                'duplicate_count': 0,
                'expected_count': unassociated_frame_count,
                'observed_count': unassociated_frame_count,
            }
            for topic in REPLAY.UNASSOCIATED_CAMERA_EVIDENCE_TOPICS
        },
        'lidar_camera_recorder_coverage': {'complete': True},
        'camera_gap_quality': {
            'count': total_camera_gap_count,
            'association_count': association_gap_count,
            'schedule_count': schedule_gap_count,
            'within_budget': True},
        'lidar_gap_quality': {'count': 0, 'within_budget': True},
    }
    if unassociated_frame_count:
        validation.update({
            'five_sensor_recorder_coverage': {'complete': True},
            'sensor_quality': {
                'imu': {},
                'gnss_nav': {
                    'antenna_setup': 'dual_antenna',
                    'crc_policy': 'not_evaluated_by_operator_requirement',
                },
                'gnss_rmc': {},
            },
        })
    (session / 'validation.json').write_text(
        json.dumps(validation), encoding='utf-8')
    (session / 'health.json').write_text(
        json.dumps(health), encoding='utf-8')
    return session


def _set_recorder_backlog(session, positive_count, negative_count=0,
                          delivery_positive_count=None,
                          delivery_negative_count=None,
                          delivery_semantics=None):
    validation_path = session / 'validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    threshold_ns = 500_000_000
    validation['association_timing']['receive_to_recorder_ingest'] = {
        'threshold_ns': threshold_ns,
        'over_limit_count': positive_count + negative_count,
        'positive_over_limit_count': positive_count,
        'negative_over_limit_count': negative_count,
    }
    validation['delivery_latency'] = {
        'threshold_ns': threshold_ns,
        'semantics': (
            REPLAY.BUFFERED_DELIVERY_SEMANTICS
            if delivery_semantics is None else delivery_semantics),
        'positive_over_limit_count': (
            positive_count if delivery_positive_count is None
            else delivery_positive_count),
        'negative_over_limit_count': (
            negative_count if delivery_negative_count is None
            else delivery_negative_count),
    }
    validation_path.write_text(json.dumps(validation), encoding='utf-8')


def test_installed_package_resources_exist():
    share = Path(get_package_share_directory('autohar_data_capture'))
    for relative in (
            'launch/capture.launch.py',
            'launch/replay.launch.py',
            'launch/live_view.launch.py',
            'README.md',
            'LICENSE'):
        assert (share / relative).is_file(), relative


def test_launch_descriptions_construct():
    assert CAPTURE.generate_launch_description() is not None
    assert LIVE.generate_launch_description() is not None
    assert REPLAY.generate_launch_description() is not None


def test_capture_is_one_command_but_keeps_backend_gates():
    arguments = CAPTURE._backend_arguments(
        'field', '0', '/data', CAPTURE.DEFAULT_HARDWARE_READY,
        CAPTURE.DEFAULT_ALLOW_LIVE_VIEW_LOAD,
        CAPTURE.DEFAULT_DEFER_VALIDATION)
    assert arguments == {
        'session_label': 'field',
        'duration': '0',
        'capture_root': '/data',
        'assume_yes': 'false',
        'allow_live_view_load': 'false',
        'defer_validation': 'false',
    }
    assert CAPTURE._backend_arguments(
        'field', '60', '/data', 'true', 'true', 'true') == {
            'session_label': 'field',
            'duration': '60',
            'capture_root': '/data',
            'assume_yes': 'true',
            'allow_live_view_load': 'true',
            'defer_validation': 'true',
        }
    source = (PACKAGE_ROOT / 'launch' / 'capture.launch.py').read_text()
    for forbidden in ('skip-preflight', 'skip-validate', 'bash -c'):
        assert forbidden not in source
    assert CAPTURE.DEFAULT_DURATION_S == '0'
    assert CAPTURE.DEFAULT_HARDWARE_READY == 'false'
    assert CAPTURE.DEFAULT_ALLOW_LIVE_VIEW_LOAD == 'false'
    assert CAPTURE.DEFAULT_DEFER_VALIDATION == 'false'
    assert CAPTURE.CAPTURE_DOMAIN_ID == '0'
    assert CAPTURE.CAPTURE_RMW == 'rmw_fastrtps_cpp'
    assert CAPTURE.CAPTURE_CONFIG.endswith('/capture.env')


def test_capture_and_replay_share_auto_default():
    assert CAPTURE.DEFAULT_CAPTURE_ROOT == 'auto'
    assert REPLAY.DEFAULT_CAPTURE_ROOT == 'auto'
    assert REPLAY.PRIMARY_CAPTURE_ROOT == (
        '/media/router/recording2/Lidar_Camera_Data')
    assert REPLAY.FALLBACK_CAPTURE_ROOT.endswith('/data/sync_capture')
    assert REPLAY.LEGACY_CAPTURE_ROOTS == (
        '/data/Lidar_Camera_Data', '/media/router/Store/Lidar_Camera_Data')


def test_live_view_requires_explicit_load_acknowledgement():
    assert LIVE._backend_arguments(
        LIVE.DEFAULT_ACKNOWLEDGE_CAPTURE_LOAD) == {
            'acknowledge_capture_load': 'false'}
    assert LIVE._backend_arguments('true') == {
        'acknowledge_capture_load': 'true'}
    source = (PACKAGE_ROOT / 'launch' / 'live_view.launch.py').read_text()
    for forbidden in ('ct020_driver_node', 'gpio_trigger', 'ros2 bag'):
        assert forbidden not in source


def test_latest_selects_newest_clean_validated_session(tmp_path):
    older = _make_session(tmp_path, '20260810T010101Z_older')
    newer = _make_session(tmp_path, '20260810T020202Z_newer')
    assert REPLAY._resolve_session('latest', tmp_path) == newer.resolve()
    assert REPLAY._resolve_session(older.name, tmp_path) == older.resolve()
    assert REPLAY._resolve_session(str(newer), tmp_path) == newer.resolve()


def test_latest_accepts_newest_validated_with_gaps_session(tmp_path):
    _make_session(tmp_path, '20260810T010101Z_clean')
    degraded = _make_session(
        tmp_path, '20260810T020202Z_gap',
        marker='VALIDATED_WITH_GAPS')

    assert REPLAY._resolve_session('latest', tmp_path) == degraded.resolve()


def test_replay_accepts_schedule_only_validated_with_gaps_session(tmp_path):
    session = _make_session(
        tmp_path, '20260810T020202Z_schedule_gap',
        marker='VALIDATED_WITH_GAPS', schedule_gap_count=1)

    assert REPLAY._resolve_session(str(session), tmp_path) == session.resolve()


def test_replay_accepts_unassociated_frame_outside_clean_topics(tmp_path):
    session = _make_session(
        tmp_path, '20260810T020202Z_unassociated_frame',
        marker='VALIDATED_WITH_GAPS', unassociated_frame_count=1)

    assert REPLAY._resolve_session(str(session), tmp_path) == session.resolve()


def test_replay_rejects_unassociated_report_sqlite_count_mismatch(tmp_path):
    session = _make_session(
        tmp_path, '20260810T020203Z_unassociated_count_mismatch',
        marker='VALIDATED_WITH_GAPS', unassociated_frame_count=1)
    validation_path = session / 'validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    for counts in (
            validation['sqlite_topic_counts'],
            validation['database_files'][0]['topic_counts']):
        counts['/camera/unassociated_image_raw'] = 0
        counts['/diagnostics'] = counts.get('/diagnostics', 0) + 1
    validation_path.write_text(json.dumps(validation), encoding='utf-8')

    with pytest.raises(ValueError, match='sqlite topic counts'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_replay_accepts_structurally_valid_positive_recorder_backlog(tmp_path):
    session = _make_session(tmp_path, '20260810T020202Z_recorder_backlog')
    _set_recorder_backlog(
        session, positive_count=3, delivery_positive_count=5)

    assert REPLAY._resolve_session(str(session), tmp_path) == session.resolve()


def test_replay_rejects_negative_recorder_timing(tmp_path):
    session = _make_session(tmp_path, '20260810T020202Z_negative_timing')
    _set_recorder_backlog(session, positive_count=0, negative_count=1)

    with pytest.raises(ValueError, match='recorder timing'):
        REPLAY._resolve_session(str(session), tmp_path)


@pytest.mark.parametrize(
    ('delivery_positive_count', 'delivery_semantics'),
    [(2, None), (3, 'untrusted semantics')])
def test_positive_recorder_backlog_requires_matching_delivery_evidence(
        tmp_path, delivery_positive_count, delivery_semantics):
    session = _make_session(tmp_path, '20260810T020202Z_bad_delivery')
    _set_recorder_backlog(
        session, positive_count=3,
        delivery_positive_count=delivery_positive_count,
        delivery_semantics=delivery_semantics)

    with pytest.raises(ValueError, match='recorder timing'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_replay_rejects_inconsistent_recorder_timing_counts(tmp_path):
    session = _make_session(tmp_path, '20260810T020202Z_bad_counts')
    _set_recorder_backlog(session, positive_count=3)
    validation_path = session / 'validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    timing = validation['association_timing']['receive_to_recorder_ingest']
    timing['over_limit_count'] = 4
    validation_path.write_text(json.dumps(validation), encoding='utf-8')

    with pytest.raises(ValueError, match='recorder timing'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_replay_rejects_source_timing_over_limit(tmp_path):
    session = _make_session(tmp_path, '20260810T020202Z_bad_source_timing')
    validation_path = session / 'validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    source_timing = validation['association_timing'][
        'source_header_to_receive']
    source_timing['over_limit_count'] = 1
    validation_path.write_text(json.dumps(validation), encoding='utf-8')

    with pytest.raises(ValueError, match='source timing'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_latest_ignores_newer_unvalidated_or_invalid_session(tmp_path):
    clean = _make_session(tmp_path, '20260810T010101Z_clean')
    _make_session(
        tmp_path, '20260810T020202Z_invalid', marker='INVALID', clean=False)
    unmarked = tmp_path / '20260810T030303Z_running'
    unmarked.mkdir()
    pending = tmp_path / '20260810T040404Z_pending'
    pending.mkdir()
    (pending / 'VALIDATION_PENDING').write_text(
        'VALIDATION_PENDING\n', encoding='utf-8')
    assert REPLAY._resolve_session('latest', tmp_path) == clean.resolve()
    selected, skipped = REPLAY._resolve_session_details('latest', tmp_path)
    assert selected == clean.resolve()
    assert [item[1] for item in skipped] == [
        pending.name, unmarked.name, '20260810T020202Z_invalid']
    assert skipped[0][2] == 'VALIDATION_PENDING'
    warning = REPLAY._format_skipped_warning(selected, skipped)
    assert 'WARNING' in warning
    assert unmarked.name in warning


def test_latest_fails_on_corrupt_claimed_validated_session(tmp_path):
    _make_session(tmp_path, '20260810T010101Z_clean')
    bad = _make_session(tmp_path, '20260810T020202Z_bad')
    (bad / 'validation.json').write_text('{bad json', encoding='utf-8')
    with pytest.raises(ValueError, match='JSON'):
        REPLAY._resolve_session('latest', tmp_path)


def test_conflicting_marker_or_unclean_health_is_rejected(tmp_path):
    conflict = _make_session(tmp_path, '20260810T010101Z_conflict')
    (conflict / 'INVALID').write_text('INVALID\n', encoding='utf-8')
    with pytest.raises(ValueError, match='conflicting'):
        REPLAY._resolve_session(str(conflict), tmp_path)
    unclean = _make_session(
        tmp_path, '20260810T020202Z_unclean', clean=False)
    with pytest.raises(ValueError, match='not clean'):
        REPLAY._resolve_session(str(unclean), tmp_path)


def test_validated_session_with_pending_marker_is_rejected(tmp_path):
    session = _make_session(tmp_path, '20260810T010101Z_pending')
    (session / 'VALIDATION_PENDING').write_text(
        'VALIDATION_PENDING\n', encoding='utf-8')
    with pytest.raises(ValueError, match='conflicting'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_invalid_diagnostic_requires_explicit_absolute_session(tmp_path):
    with pytest.raises(ValueError, match='explicit absolute'):
        REPLAY._resolve_invalid_diagnostic_session('latest', tmp_path)
    with pytest.raises(ValueError, match='explicit absolute'):
        REPLAY._resolve_invalid_diagnostic_session('relative_session', tmp_path)


@pytest.mark.parametrize('marker_content', (
    'INVALID\n',
    'INVALID - inspect validation.json and logs; data preserved\n',
    'INVALID - shutdown result persistence failed; data preserved\n',
))
def test_invalid_diagnostic_accepts_only_one_regular_invalid_marker(
        tmp_path, marker_content):
    session = _make_session(
        tmp_path, '20260810T020202Z_invalid', marker='INVALID', clean=False)
    (session / 'INVALID').write_text(marker_content, encoding='utf-8')
    selected, skipped, warnings = REPLAY._resolve_invalid_diagnostic_session(
        str(session), str(tmp_path))
    assert selected == session.resolve()
    assert skipped == []
    assert warnings == []


@pytest.mark.parametrize(
    'conflicting_marker', (
        *REPLAY.ACCEPTED_MARKERS, 'ABORTED', 'VALIDATION_PENDING'))
def test_invalid_diagnostic_rejects_conflicting_marker(
        tmp_path, conflicting_marker):
    session = _make_session(
        tmp_path, '20260810T020204Z_invalid_conflict',
        marker='INVALID', clean=False)
    (session / conflicting_marker).write_text(
        conflicting_marker + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='exactly one regular INVALID'):
        REPLAY._resolve_invalid_diagnostic_session(
            str(session), str(tmp_path))


def test_invalid_diagnostic_rejects_linked_invalid_marker(tmp_path):
    session = _make_session(
        tmp_path, '20260810T020205Z_invalid_link', marker=None, clean=False)
    marker = session / 'INVALID'
    target = tmp_path / 'invalid-marker-target'

    marker.symlink_to(target)
    with pytest.raises(ValueError, match='exactly one regular INVALID'):
        REPLAY._resolve_invalid_diagnostic_session(
            str(session), str(tmp_path))

    marker.unlink()
    target.write_text('INVALID\n', encoding='utf-8')
    marker.symlink_to(target)
    with pytest.raises(ValueError, match='exactly one regular INVALID'):
        REPLAY._resolve_invalid_diagnostic_session(
            str(session), str(tmp_path))


def test_invalid_diagnostic_rejects_bad_marker_or_incomplete_bag(tmp_path):
    session = _make_session(
        tmp_path, '20260810T020203Z_invalid_structure',
        marker='INVALID', clean=False)
    marker = session / 'INVALID'
    for bad_content in (
            'not-invalid\n', 'INVALID - \n', 'INVALID - other reason\n',
            'INVALID\nextra\n'):
        marker.write_text(bad_content, encoding='utf-8')
        with pytest.raises(ValueError, match='marker content'):
            REPLAY._resolve_invalid_diagnostic_session(
                str(session), str(tmp_path))

    marker.write_text('INVALID - ' + 'x' * 4096, encoding='utf-8')
    with pytest.raises(ValueError, match='marker content'):
        REPLAY._resolve_invalid_diagnostic_session(
            str(session), str(tmp_path))

    marker.write_text(
        'INVALID - inspect validation.json and logs; data preserved\n',
        encoding='utf-8')
    (session / 'rosbag2' / 'metadata.yaml').unlink()
    with pytest.raises(ValueError, match='metadata.yaml'):
        REPLAY._resolve_invalid_diagnostic_session(
            str(session), str(tmp_path))


def test_dangling_conflict_marker_is_rejected(tmp_path):
    session = _make_session(tmp_path, '20260810T010101Z_conflict')
    (session / 'ABORTED').symlink_to(session / 'missing-target')
    with pytest.raises(ValueError, match='conflicting'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_report_and_database_inventory_must_match(tmp_path):
    session = _make_session(tmp_path, '20260810T010101Z_clean')
    validation_path = session / 'validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    validation['health']['terminal'] = False
    validation_path.write_text(json.dumps(validation), encoding='utf-8')
    with pytest.raises(ValueError, match='does not match'):
        REPLAY._resolve_session(str(session), tmp_path)

    validation['health']['terminal'] = True
    validation['database_files'][0]['size_bytes'] += 1
    validation_path.write_text(json.dumps(validation), encoding='utf-8')
    with pytest.raises(ValueError, match='size or message'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_absolute_session_must_belong_to_capture_root(tmp_path):
    root = tmp_path / 'root'
    other = tmp_path / 'other'
    root.mkdir()
    other.mkdir()
    session = _make_session(other, '20260810T010101Z_clean')
    with pytest.raises(ValueError, match='direct child'):
        REPLAY._resolve_session(str(session), root)


def test_symlinked_bag_or_evidence_is_rejected(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'metadata.yaml').write_text('metadata\n', encoding='utf-8')
    (outside / 'rosbag2_0.db3').write_bytes(b'db')
    session = _make_session(tmp_path, '20260810T010101Z_linked')
    bag = session / 'rosbag2'
    for path in bag.iterdir():
        path.unlink()
    bag.rmdir()
    bag.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='real directory'):
        REPLAY._resolve_session(str(session), tmp_path)


def test_latest_rejects_ambiguous_timestamp(tmp_path):
    _make_session(tmp_path, '20260810T010101Z_first')
    _make_session(tmp_path, '20260810T010101Z_second')
    with pytest.raises(ValueError, match='ambiguous'):
        REPLAY._resolve_session('latest', tmp_path)


def test_auto_replay_selects_newest_across_two_roots(tmp_path):
    primary = tmp_path / 'primary'
    fallback = tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    _make_session(fallback, '20260810T010101Z_workspace')
    newest = _make_session(primary, '20260810T020202Z_external')
    selected, skipped = REPLAY._resolve_across_roots(
        'latest', [primary, fallback])
    assert selected == newest.resolve()
    assert skipped == []


def test_auto_replay_rejects_cross_root_timestamp_tie(tmp_path):
    primary = tmp_path / 'primary'
    fallback = tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    _make_session(primary, '20260810T010101Z_primary')
    _make_session(fallback, '20260810T010101Z_fallback')
    with pytest.raises(ValueError, match='ambiguous'):
        REPLAY._resolve_across_roots('latest', [primary, fallback])


def test_auto_replay_rejects_duplicate_basename(tmp_path):
    primary = tmp_path / 'primary'
    fallback = tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    name = '20260810T010101Z_same'
    _make_session(primary, name)
    _make_session(fallback, name)
    with pytest.raises(ValueError, match='ambiguous'):
        REPLAY._resolve_across_roots(name, [primary, fallback])


def test_auto_root_discovery_skips_missing_primary(tmp_path):
    fallback = tmp_path / 'fallback'
    fallback.mkdir()
    roots, warnings = REPLAY._discover_auto_roots(
        tmp_path / 'missing', fallback,
        external_probe=lambda _path: True)
    assert roots == [fallback.resolve()]
    assert any('absent' in warning for warning in warnings)


def test_capture_config_and_replay_primary_agree():
    import shlex
    config = PACKAGE_ROOT.parents[1] / 'scripts/sync_capture/capture.env'
    assignments = dict(
        line.split('=', 1) for line in config.read_text().splitlines()
        if line.startswith(('CAPTURE_PRIMARY_ROOT=', 'CAPTURE_FALLBACK_ROOT=')))
    assert shlex.split(assignments['CAPTURE_PRIMARY_ROOT']) == [REPLAY.PRIMARY_CAPTURE_ROOT]
    fallback = shlex.split(assignments['CAPTURE_FALLBACK_ROOT'])[0]
    assert fallback.replace('${AUTOHAR_WS}', CAPTURE.WORKSPACE_ROOT) == REPLAY.FALLBACK_CAPTURE_ROOT


def test_auto_discovery_keeps_historical_roots_and_deduplicates(tmp_path):
    primary, legacy, fallback = [tmp_path / name for name in ('recording2', 'old', 'workspace')]
    for path in (primary, legacy, fallback):
        path.mkdir()
    _make_session(primary, '20261011T010101Z_current')
    newest = _make_session(legacy, '20261012T010101Z_history')
    roots, warnings = REPLAY._discover_auto_roots(
        primary, fallback, external_probe=lambda _path: True,
        legacy_roots=[legacy, primary, legacy])
    assert roots == [primary.resolve(), legacy.resolve(), fallback.resolve()]
    assert warnings == []
    selected, skipped = REPLAY._resolve_across_roots('latest', roots)
    assert selected == newest.resolve()
    assert skipped == []


def test_auto_discovery_skips_unmounted_external_roots(tmp_path):
    primary, legacy, fallback = [tmp_path / name for name in ('recording2', 'old', 'workspace')]
    for path in (primary, legacy, fallback):
        path.mkdir()
    roots, warnings = REPLAY._discover_auto_roots(
        primary, fallback, external_probe=lambda path: path == legacy,
        legacy_roots=[legacy])
    assert roots == [legacy.resolve(), fallback.resolve()]
    assert any('not on a distinct mounted disk' in warning for warning in warnings)


def test_auto_discovery_rejects_symlinked_historical_root(tmp_path):
    primary, fallback = tmp_path / 'primary', tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    linked = tmp_path / 'linked'
    linked.symlink_to(primary, target_is_directory=True)
    with pytest.raises(ValueError, match='must not be a symlink'):
        REPLAY._discover_auto_roots(
            primary, fallback, external_probe=lambda _path: True,
            legacy_roots=[linked])


def test_auto_discovery_defaults_include_current_and_legacy_disks(monkeypatch, tmp_path):
    primary, legacy, fallback = [tmp_path / name for name in ('recording2', 'old', 'workspace')]
    for path in (primary, legacy, fallback):
        path.mkdir()
    monkeypatch.setattr(REPLAY, 'PRIMARY_CAPTURE_ROOT', str(primary))
    monkeypatch.setattr(REPLAY, 'LEGACY_CAPTURE_ROOTS', (str(legacy),))
    monkeypatch.setattr(REPLAY, 'FALLBACK_CAPTURE_ROOT', str(fallback))
    roots, warnings = REPLAY._discover_auto_roots(external_probe=lambda _path: True)
    assert roots == [primary.resolve(), legacy.resolve(), fallback.resolve()]
    assert warnings == []


def test_explicit_replay_root_never_searches_other_root(tmp_path):
    explicit = tmp_path / 'explicit'
    other = tmp_path / 'other'
    explicit.mkdir()
    other.mkdir()
    _make_session(other, '20260810T010101Z_elsewhere')
    with pytest.raises(ValueError, match='no VALIDATED'):
        REPLAY._resolve_requested_session_details(
            'latest', explicit,
            primary=other, fallback=other,
            external_probe=lambda _path: True)


def test_replay_backend_is_clean_validated_and_starts_at_zero(tmp_path):
    session = _make_session(tmp_path, '20260810T010101Z_clean')
    arguments = REPLAY._backend_arguments(
        session, '0.5', '0.0', False, True)
    assert arguments['bag_path'] == str(session)
    assert arguments['require_validated'] == 'true'
    assert arguments['start_offset_s'] == '0.0'
    assert arguments['show_rviz'] == 'true'
    assert arguments['show_rqt'] == 'false'
    assert arguments['domain_id'] == '88'
    assert arguments['view_mode'] == 'joint'
    assert arguments['gnss_max_path_points'] == '5000'
    lidar_arguments = REPLAY._backend_arguments(
        session, '4.0', '0.0', False, True,
        view_mode='lidar')
    assert lidar_arguments['view_mode'] == 'lidar'
    gnss_arguments = REPLAY._backend_arguments(
        session, '4.0', '0.0', False, True,
        view_mode='gnss', gnss_max_path_points='1234')
    assert gnss_arguments['view_mode'] == 'gnss'
    assert gnss_arguments['gnss_max_path_points'] == '1234'
    diagnostic_arguments = REPLAY._backend_arguments(
        session, '0.5', '0.0', False, False,
        require_validated=False)
    assert diagnostic_arguments['require_validated'] == 'false'
    camera_arguments = REPLAY._backend_arguments(
        session, '5.0', '30.0', False, True, view_mode='camera')
    assert camera_arguments['rate'] == '5.0'
    assert camera_arguments['show_rviz'] == 'false'
    assert camera_arguments['show_rqt'] == 'true'
    camera_headless = REPLAY._backend_arguments(
        session, '5.0', '30.0', False, False, view_mode='camera')
    assert camera_headless['show_rviz'] == 'false'
    assert camera_headless['show_rqt'] == 'false'
    with pytest.raises(ValueError, match='view_mode'):
        REPLAY._backend_arguments(
            session, '1.0', '0.0', False, True,
            view_mode='unsupported')


def test_live_and_replay_setup_include_one_backend(monkeypatch, tmp_path):
    monkeypatch.setenv('DISPLAY', ':0')
    live_actions = LIVE._setup(LaunchContext())
    assert sum(isinstance(action, IncludeLaunchDescription)
               for action in live_actions) == 1

    session = _make_session(tmp_path, '20260810T010101Z_clean')
    context = LaunchContext()
    context.launch_configurations.update({
        'session': session.name,
        'capture_root': str(tmp_path),
        'rate': '0.5',
        'start_offset_s': '0.0',
        'loop': 'false',
        'gui': 'true',
        'allow_invalid_diagnostic': 'false',
        'view_mode': 'joint',
        'gnss_max_path_points': '5000',
    })
    replay_actions = REPLAY._setup(context)
    assert sum(isinstance(action, IncludeLaunchDescription)
               for action in replay_actions) == 1


@pytest.mark.parametrize('value', ['../bad', 'bad/name', ''])
def test_explicit_relative_session_name_is_safe(tmp_path, value):
    with pytest.raises(ValueError, match='session'):
        REPLAY._resolve_session(value, tmp_path)
