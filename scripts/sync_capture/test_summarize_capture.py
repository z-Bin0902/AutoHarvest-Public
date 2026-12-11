import importlib.util
import json
from pathlib import Path

import pytest


MODULE = Path(__file__).with_name('summarize_capture.py')
SPEC = importlib.util.spec_from_file_location('capture_summary', MODULE)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


def _session(tmp_path, marker='VALIDATED'):
    session = tmp_path / '20260812T000000Z_test'
    (session / 'logs').mkdir(parents=True)
    (session / marker).write_text(marker + '\n', encoding='utf-8')
    (session / 'manifest.txt').write_text(
        'effective_capture_root=/media/router/Store/Lidar_Camera_Data\n'
        'capture_root_source=external_primary\n'
        'requested_duration_s=60\n'
        'camera_frequency_hz=10\n'
        'gnss_time_source=NMEA-only_without_verified_PPS\n',
        encoding='utf-8')
    if marker in ('VALIDATED', 'VALIDATED_WITH_GAPS'):
        (session / 'shutdown_result.env').write_text(
            'valid=1\nhardware_safe=1\nresidual_groups=0\n'
            f'quality_state={marker}\n',
            encoding='utf-8')
    return session


def test_validated_summary_contains_environment_data_and_status(tmp_path):
    session = _session(tmp_path)
    health = {
        'capture_started': True, 'terminal': True, 'clean_shutdown': True,
        'faults': [],
        'camera_diagnostics': {
            'matched_frames': '12', 'prepared_frames': '12',
            'enqueued_frames': '12', 'published_pairs': '12',
            'publish_queue_overflows': '0'},
        'trigger_diagnostics': {
            'successful_edges': '12', 'gpio_low_confirmed': 'true'},
    }
    report = {
        'valid': True, 'quality_state': 'VALIDATED',
        'errors': [], 'warnings': [], 'health': health,
        'total_messages': 61, 'duration_s': 1.2,
        'sqlite_topic_counts': {
            '/camera/trigger_event': 12, '/camera/image_raw': 12,
            '/camera/camera_info': 12,
            '/camera/frame_trigger_association': 12, '/iv_points': 13},
        'database_files': [{'size_bytes': 1234, 'message_count': 61}],
    }
    (session / 'health.json').write_text(json.dumps(health), encoding='utf-8')
    (session / 'validation.json').write_text(json.dumps(report), encoding='utf-8')
    text = SUMMARY.write_summary(session).read_text(encoding='utf-8')
    assert 'final_state=VALIDATED' in text
    assert 'effective_capture_root=/media/router/Store/Lidar_Camera_Data' in text
    assert 'total_messages=61' in text
    assert 'database_bytes=1234' in text
    assert 'topic_count./camera/image_raw=12' in text
    assert 'matched_frames=12' in text
    assert 'gpio_successful_edges=12' in text


def test_validated_with_gaps_summary_preserves_quality_counts(tmp_path):
    session = _session(tmp_path, 'VALIDATED_WITH_GAPS')
    health = {
        'capture_started': True, 'terminal': True, 'clean_shutdown': True,
        'faults': [], 'recoverable_camera_gaps': 1,
        'recoverable_camera_schedule_gaps': 1,
        'recoverable_camera_total_gaps': 2,
        'recoverable_lidar_gaps': 1,
        'excluded_camera_trigger_sequences': [42, 43, 44],
        'excluded_camera_schedule_slots': [45],
        'camera_diagnostics': {}, 'trigger_diagnostics': {},
    }
    report = {
        'valid': True, 'quality_state': 'VALIDATED_WITH_GAPS',
        'errors': [], 'warnings': ['bounded gaps'], 'health': health,
    }
    (session / 'health.json').write_text(json.dumps(health), encoding='utf-8')
    (session / 'validation.json').write_text(
        json.dumps(report), encoding='utf-8')

    text = SUMMARY.write_summary(session).read_text(encoding='utf-8')

    assert 'final_state=VALIDATED_WITH_GAPS' in text
    assert 'quality_state=VALIDATED_WITH_GAPS' in text
    assert 'recoverable_camera_gaps=1' in text
    assert 'recoverable_camera_schedule_gaps=1' in text
    assert 'recoverable_camera_total_gaps=2' in text
    assert 'excluded_camera_schedule_slots=[45]' in text
    assert 'recoverable_lidar_gaps=1' in text


@pytest.mark.parametrize('marker', ['INVALID', 'ABORTED'])
def test_failure_summary_survives_missing_or_bad_reports(tmp_path, marker):
    session = _session(tmp_path, marker)
    (session / 'validation.json').write_text('{bad json', encoding='utf-8')
    (session / 'logs' / 'run.log').write_text(
        '[FAIL] first real failure\n', encoding='utf-8')
    text = SUMMARY.write_summary(session).read_text(encoding='utf-8')
    assert f'final_state={marker}' in text
    assert 'log_error_finding_count=1' in text
    assert 'first real failure' in text
    assert 'cannot parse validation.json' in text


def test_validation_traceback_is_reported_without_validation_json(tmp_path):
    session = _session(tmp_path, 'INVALID')
    (session / 'validation.log').write_text(
        'Traceback (most recent call last):\n'
        '  File "validate_capture.py", line 1, in <module>\n'
        'RuntimeError: first validator failure\n',
        encoding='utf-8')
    text = SUMMARY.write_summary(session).read_text(encoding='utf-8')
    assert 'final_state=INVALID' in text
    assert 'log_error_finding_count=1' in text
    assert 'validation.log:1: Traceback (most recent call last):' in text
    assert 'validation.json=missing' in text


def test_network_delta_and_reset_are_explicit(tmp_path):
    session = _session(tmp_path)
    (session / 'logs' / 'camera_network_start.env').write_text(
        'rx_errors=2\nrx_dropped=9\ntx_errors=5\n', encoding='utf-8')
    (session / 'logs' / 'camera_network_end.env').write_text(
        'rx_errors=7\nrx_dropped=3\ntx_errors=5\n', encoding='utf-8')
    text = SUMMARY.build_summary(session)
    assert 'rx_errors.delta=5' in text
    assert 'rx_errors.counter_reset=false' in text
    assert 'rx_dropped.delta=null' in text
    assert 'rx_dropped.counter_reset=true' in text
    assert 'tx_errors.delta=0' in text


def test_udp_error_deltas_are_preserved_with_network_evidence(tmp_path):
    session = _session(tmp_path)
    (session / 'logs' / 'camera_network_start.env').write_text(
        'UdpInErrors=340\nUdpRcvbufErrors=340\n', encoding='utf-8')
    (session / 'logs' / 'camera_network_end.env').write_text(
        'UdpInErrors=1868\nUdpRcvbufErrors=1868\n', encoding='utf-8')
    text = SUMMARY.build_summary(session)
    assert 'UdpInErrors.delta=1528' in text
    assert 'UdpInErrors.counter_reset=false' in text
    assert 'UdpRcvbufErrors.delta=1528' in text
    assert 'udp_counter_scope=host_global' in text


def test_eth1_mac_fifo_overflow_delta_is_preserved(tmp_path):
    session = _session(tmp_path)
    (session / 'logs' / 'camera_network_start.env').write_text(
        'link_mtu=8000\nlink_max_mtu=8000\n'
        'mmc_rx_fifo_overflow=124\n', encoding='utf-8')
    (session / 'logs' / 'camera_network_end.env').write_text(
        'link_mtu=8000\nlink_max_mtu=8000\n'
        'mmc_rx_fifo_overflow=1003\n', encoding='utf-8')
    text = SUMMARY.build_summary(session)
    assert 'mac_counter_scope=eth1_driver_ethtool' in text
    assert 'link_mtu=8000' in text
    assert 'link_max_mtu=8000' in text
    assert 'mmc_rx_fifo_overflow.delta=879' in text
    assert 'mmc_rx_fifo_overflow.counter_reset=false' in text


def test_conflicting_markers_never_report_validated(tmp_path):
    session = _session(tmp_path)
    (session / 'INVALID').write_text('INVALID\n', encoding='utf-8')
    text = SUMMARY.build_summary(session)
    assert 'final_state=CONFLICT' in text
    assert 'conflicting final markers' in text


def test_pending_marker_is_reported_without_claiming_validation(tmp_path):
    session = _session(tmp_path, 'INVALID')
    (session / 'INVALID').unlink()
    (session / 'VALIDATION_PENDING').write_text(
        'VALIDATION_PENDING\n', encoding='utf-8')
    (session / 'shutdown_result.env').write_text(
        'schema_version=1\nvalid=0\nhardware_safe=1\n'
        'quality_state=VALIDATION_PENDING\nresidual_groups=0\n',
        encoding='utf-8')

    text = SUMMARY.build_summary(session)

    assert 'final_state=VALIDATION_PENDING' in text
    assert 'final_state=UNKNOWN' not in text
    assert 'VALIDATION_PENDING=present' in text


def test_output_must_stay_in_session(tmp_path):
    session = _session(tmp_path)
    with pytest.raises(ValueError, match='directly inside'):
        SUMMARY.write_summary(session, tmp_path / 'outside.log')


def test_session_context_supports_early_aborted_run(tmp_path):
    session = _session(tmp_path, 'ABORTED')
    (session / 'manifest.txt').unlink()
    (session / 'session_context.env').write_text(
        'camera_interface=eth1\ngnss_device=/dev/gnss_com2\n'
        'gpio_chip=gpiochip1\ngpio_line=9\n', encoding='utf-8')
    text = SUMMARY.build_summary(session)
    assert 'camera_interface=eth1' in text
    assert 'gnss_device=/dev/gnss_com2' in text
    assert 'gpio_chip=gpiochip1' in text
    assert 'gpio_line=9' in text


def test_validated_marker_requires_reports_and_safe_shutdown(tmp_path):
    session = _session(tmp_path)
    text = SUMMARY.build_summary(session)
    assert 'final_state=INCONSISTENT' in text
    assert 'VALIDATED marker conflicts' in text
