#!/usr/bin/env python3
"""Generate a compact per-session capture summary using only stdlib."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile


MARKERS = (
    "VALIDATED",
    "VALIDATED_WITH_GAPS",
    "INVALID",
    "ABORTED",
    "VALIDATION_PENDING",
)
TOPICS = (
    "/camera/trigger_event",
    "/camera/image_raw",
    "/camera/camera_info",
    "/camera/frame_trigger_association",
    "/iv_points",
    "/imu/data",
    "/gnss/rmc",
    "/gnss/nav",
    "/gnss/nav/raw",
)
DETAIL_LIMIT = 50


def _text(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("\r", "\\r").replace("\n", "\\n")


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _sequence(value):
    return value if isinstance(value, list) else []


def _read_json(path, notes):
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        notes.append(f"cannot parse {path.name}: {exc}")
        return {}
    if not isinstance(value, dict):
        notes.append(f"{path.name} root is not an object")
        return {}
    return value


def _read_env(path, notes):
    values = {}
    if not path.is_file():
        return values
    try:
        stream = path.open(encoding="utf-8", errors="replace")
    except OSError as exc:
        notes.append(f"cannot read {path.name}: {exc}")
        return values
    with stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line or line.startswith("===") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if re.fullmatch(r"[A-Za-z0-9_.:/-]+", key):
                values[key] = value
    return values


def _marker(session, notes):
    present = []
    corrupt = []
    for name in MARKERS:
        path = session / name
        if not os.path.lexists(path):
            continue
        if path.is_symlink() or not path.is_file():
            corrupt.append(name)
        else:
            present.append(name)
    if corrupt:
        notes.append("invalid final marker entries: " + ",".join(corrupt))
        return "CORRUPT"
    if len(present) == 1:
        return present[0]
    if not present:
        notes.append("no final marker is present")
        return "UNKNOWN"
    notes.append("conflicting final markers: " + ",".join(present))
    return "CONFLICT"


def _scan_errors(session):
    count = 0
    details = []
    pattern = re.compile(r"\[(?:FAIL|ERROR)\]|traceback", re.I)
    paths = [session / "preflight.log", session / "validation.log"]
    logs = session / "logs"
    if logs.is_dir():
        paths.extend(sorted(logs.glob("*.log")))
    for path in paths:
        if not path.is_file():
            continue
        try:
            stream = path.open(encoding="utf-8", errors="replace")
        except OSError as exc:
            count += 1
            if len(details) < DETAIL_LIMIT:
                details.append(f"cannot scan {path.name}: {exc}")
            continue
        with stream:
            for line_number, line in enumerate(stream, 1):
                if not pattern.search(line):
                    continue
                count += 1
                if len(details) < DETAIL_LIMIT:
                    relative = path.relative_to(session)
                    details.append(
                        f"{relative}:{line_number}: {line.strip()}")
    return count, details


def _section(lines, title, entries):
    lines.extend(("", f"[{title}]"))
    lines.extend(f"{key}={_text(value)}" for key, value in entries)


def build_summary(session):
    session = Path(session).resolve(strict=True)
    notes = []
    context = _read_env(session / "session_context.env", notes)
    manifest = _read_env(session / "manifest.txt", notes)
    context.update(manifest)
    manifest = context
    shutdown = _read_env(session / "shutdown_result.env", notes)
    validation = _read_json(session / "validation.json", notes)
    health = _read_json(session / "health.json", notes)
    if not health:
        health = _mapping(validation.get("health"))
    camera = _mapping(health.get("camera_diagnostics"))
    trigger = _mapping(health.get("trigger_diagnostics"))
    topics = _mapping(
        validation.get("sqlite_topic_counts") or validation.get("topic_counts"))
    start = _read_env(session / "logs" / "camera_network_start.env", notes)
    end = _read_env(session / "logs" / "camera_network_end.env", notes)
    validation_errors = [str(x) for x in _sequence(validation.get("errors"))]
    health_faults = [str(x) for x in _sequence(health.get("faults"))]
    warnings = [str(x) for x in _sequence(validation.get("warnings"))]
    log_error_count, log_errors = _scan_errors(session)
    databases = _sequence(validation.get("database_files"))
    database_bytes = sum(
        item.get("size_bytes", 0) for item in databases
        if isinstance(item, dict) and isinstance(item.get("size_bytes"), int))
    generated = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    final_state = _marker(session, notes)
    if final_state in ("VALIDATED", "VALIDATED_WITH_GAPS"):
        validation_quality = validation.get("quality_state", final_state)
        shutdown_quality = shutdown.get("quality_state", final_state)
        valid_contract = (
            validation.get("valid") is True and
            validation_quality == final_state and
            shutdown_quality == final_state and
            shutdown.get("valid") == "1" and
            shutdown.get("hardware_safe") == "1" and
            shutdown.get("residual_groups") == "0")
        if not valid_contract:
            notes.append(
                f"{final_state} marker conflicts with validation/shutdown contract")
            final_state = "INCONSISTENT"
    lines = [
        "# AutoHar synchronized capture run summary",
        "schema_version=1",
        f"generated_utc={generated}",
        f"session_dir={session}",
        f"final_state={final_state}",
        "stop_reason=" + _text(
            shutdown.get("stop_reason", manifest.get("stop_reason", "unknown"))),
    ]
    _section(lines, "test_environment", [
        ("hostname", manifest.get("hostname")),
        ("user", manifest.get("user")),
        ("effective_capture_root", manifest.get("effective_capture_root")),
        ("capture_root_source", manifest.get("capture_root_source")),
        ("capture_root_fallback_reason",
         manifest.get("capture_root_fallback_reason")),
        ("capture_filesystem", manifest.get("capture_filesystem")),
        ("requested_duration_s", manifest.get("requested_duration_s")),
        ("created_utc", manifest.get("created_utc")),
        ("capture_started_utc", manifest.get("capture_started_utc")),
        ("ended_utc", manifest.get("ended_utc", shutdown.get("ended_utc"))),
        ("ros_domain_id", manifest.get("ros_domain_id")),
        ("rmw_implementation", manifest.get("rmw_implementation")),
        ("lidar_interface", manifest.get("lidar_interface")),
        ("lidar_host_ipv4", manifest.get("lidar_host_ipv4")),
        ("lidar_ipv4", manifest.get("lidar_ipv4")),
        ("camera_interface", manifest.get("camera_interface")),
        ("camera_host_ipv4", manifest.get("camera_host_ipv4")),
        ("camera_ipv4", manifest.get("camera_ipv4")),
        ("imu_device", manifest.get("imu_device")),
        ("gnss_device", manifest.get("gnss_device")),
        ("gnss_com2_device", manifest.get("gnss_com2_device")),
        ("gnss_nav_device", manifest.get("gnss_nav_device")),
        ("gnss_nav_baud", manifest.get("gnss_nav_baud")),
        ("gnss_antenna_setup", manifest.get("gnss_antenna_setup")),
        ("gnss_nav_crc_policy", manifest.get("gnss_nav_crc_policy")),
        ("gpio_chip", manifest.get("gpio_chip")),
        ("gpio_line", manifest.get("gpio_line")),
        ("camera_frequency_hz", manifest.get("camera_frequency_hz")),
        ("camera_exposure_time_us", manifest.get("camera_exposure_time_us")),
        ("camera_aravis_socket_buffer_bytes",
         manifest.get("camera_aravis_socket_buffer_bytes")),
        ("net_core_rmem_max", manifest.get("net_core_rmem_max")),
        ("net_core_rmem_default", manifest.get("net_core_rmem_default")),
        ("allow_live_view_load", manifest.get("allow_live_view_load")),
        ("camera_rmw_implementation",
         manifest.get("camera_rmw_implementation")),
        ("camera_fastdds_publication_mode",
         manifest.get("camera_fastdds_publication_mode")),
        ("gnss_time_source", manifest.get("gnss_time_source")),
        ("camera_stamp", manifest.get("camera_stamp")),
        ("camera_trigger_to_exposure_delay",
         manifest.get("camera_trigger_to_exposure_delay")),
        ("lidar_camera_extrinsics", manifest.get("lidar_camera_extrinsics")),
        ("camera_intrinsics_present",
         manifest.get("camera_intrinsics_present")),
    ])
    _section(lines, "run_status", [
        ("validation_valid", validation.get("valid")),
        ("quality_state", validation.get("quality_state")),
        ("capture_started", health.get("capture_started")),
        ("terminal", health.get("terminal")),
        ("clean_shutdown", health.get("clean_shutdown")),
        ("hardware_safe", shutdown.get("hardware_safe")),
        ("residual_groups", shutdown.get("residual_groups")),
        ("association_state", camera.get("association_state")),
        ("camera_ready", health.get("camera_ready")),
        ("gpio_enabled", trigger.get("enabled")),
        ("gpio_state", trigger.get("gpio_state")),
        ("gpio_low_confirmed", trigger.get("gpio_low_confirmed")),
    ])
    data = [
        ("bag_duration_s", validation.get("duration_s")),
        ("camera_activity_duration_s",
         validation.get("camera_activity_duration_s")),
        ("total_messages", validation.get("total_messages")),
        ("database_file_count", len(databases) if databases else None),
        ("database_bytes", database_bytes if databases else None),
        ("camera_trigger_stamp_rate_hz",
         validation.get("camera_trigger_stamp_rate_hz")),
        ("lidar_stamp_rate_hz", validation.get("lidar_stamp_rate_hz")),
        ("lidar_maximum_stamp_gap_s",
         validation.get("lidar_maximum_stamp_gap_s")),
    ]
    data.extend(("topic_count." + topic, topics.get(topic)) for topic in TOPICS)
    _section(lines, "data_overview", data)
    sensor_quality = _mapping(validation.get("sensor_quality"))
    imu_quality = _mapping(sensor_quality.get("imu"))
    nav_quality = _mapping(sensor_quality.get("gnss_nav"))
    rmc_quality = _mapping(sensor_quality.get("gnss_rmc"))
    raw_quality = _mapping(sensor_quality.get("gnss_nav_raw"))
    coverage = _mapping(validation.get("five_sensor_recorder_coverage"))
    _section(lines, "imu_gnss_quality", [
        ("five_sensor_coverage_complete", coverage.get("complete")),
        ("imu_rate_hz", imu_quality.get("rate_hz")),
        ("imu_maximum_source_gap_s",
         imu_quality.get("maximum_source_gap_s")),
        ("imu_source_gap_count", imu_quality.get("source_gap_count")),
        ("imu_estimated_missing_samples",
         imu_quality.get("estimated_missing_samples")),
        ("imu_crc_errors", imu_quality.get("crc_errors")),
        ("imu_crc_discard_policy",
         imu_quality.get("crc_discard_policy")),
        ("imu_serial_stale_basis",
         imu_quality.get("serial_stale_basis")),
        ("gnss_nav_rate_hz", nav_quality.get("rate_hz")),
        ("gnss_nav_position_type_counts",
         nav_quality.get("position_type_counts")),
        ("gnss_heading_flag_raw_counts",
         nav_quality.get("heading_flag_raw_counts")),
        ("gnss_rmc_rate_hz", rmc_quality.get("rate_hz")),
        ("gnss_rmc_solution_status_counts",
         rmc_quality.get("solution_status_counts")),
        ("gnss_nav_raw_byte_count", raw_quality.get("byte_count")),
        ("gnss_nav_rmc_maximum_source_epoch_delta_s",
         sensor_quality.get(
             "gnss_nav_rmc_maximum_source_epoch_delta_s")),
    ])
    _section(lines, "camera_association_queue_gpio", [
        ("trigger_events",
         camera.get("trigger_events", health.get("trigger_events"))),
        ("matched_frames",
         camera.get("matched_frames", health.get("matched_frames"))),
        ("unmatched_frames", camera.get("unmatched_frames")),
        ("ambiguous_associations", camera.get("ambiguous_associations")),
        ("dropped_triggers", camera.get("dropped_triggers")),
        ("recoverable_camera_gaps",
         health.get("recoverable_camera_gaps",
                    camera.get("recoverable_camera_gaps"))),
        ("recoverable_camera_schedule_gaps",
         health.get("recoverable_camera_schedule_gaps")),
        ("recoverable_camera_total_gaps",
         health.get("recoverable_camera_total_gaps")),
        ("recoverable_lidar_gaps", health.get("recoverable_lidar_gaps")),
        ("excluded_camera_trigger_sequences",
         health.get("excluded_camera_trigger_sequences")),
        ("excluded_camera_schedule_slots",
         health.get("excluded_camera_schedule_slots")),
        ("resync_matched_frames", health.get("resync_matched_frames")),
        ("bad_buffers", camera.get("bad_buffers")),
        ("bad_buffer_associations", camera.get("bad_buffer_associations")),
        ("desync_transitions", camera.get("desync_transitions")),
        ("stream_timeout_reconnects",
         camera.get("stream_timeout_reconnects")),
        ("receive_latency_max_ms", camera.get("receive_latency_max_ms")),
        ("buffer_pop_interarrival_max_ms",
         camera.get("buffer_pop_interarrival_max_ms")),
        ("trigger_sequence_gaps", camera.get("trigger_sequence_gaps")),
        ("camera_frame_id_gaps", camera.get("camera_frame_id_gaps")),
        ("prepared_frames", camera.get("prepared_frames")),
        ("enqueued_frames", camera.get("enqueued_frames")),
        ("published_pairs", camera.get("published_pairs")),
        ("publish_queue_highwater", camera.get("publish_queue_highwater")),
        ("publish_queue_overflows", camera.get("publish_queue_overflows")),
        ("publish_failures", camera.get("publish_failures")),
        ("publish_discarded", camera.get("publish_discarded")),
        ("publish_queue_depth", camera.get("publish_queue_depth")),
        ("publish_queue_reserved", camera.get("publish_queue_reserved")),
        ("publish_inflight", camera.get("publish_inflight")),
        ("publish_pipeline_fatal", camera.get("publish_pipeline_fatal")),
        ("gpio_successful_edges", trigger.get("successful_edges")),
        ("gpio_missed_schedule_slots", trigger.get("missed_schedule_slots")),
        ("gpio_high_set_errors", trigger.get("high_set_errors")),
        ("gpio_low_set_errors", trigger.get("low_set_errors")),
        ("gpio_event_publish_errors", trigger.get("event_publish_errors")),
        ("gpio_realtime_clock_steps", trigger.get("realtime_clock_steps")),
    ])
    inspection = _mapping(validation.get("database_inspection"))
    _section(lines, "database_integrity", [
        ("inspection_complete", inspection.get("complete")),
        ("inventory_complete", inspection.get("inventory_complete")),
        ("record_scan_complete", inspection.get("record_scan_complete")),
        ("record_error_count", inspection.get("record_error_count")),
        ("fatal_error", inspection.get("fatal_error")),
    ])
    phc = _mapping(validation.get("phc_health"))
    _section(lines, "time_sync", [
        ("phc_worst_status", phc.get("worst_status")),
        ("phc_last_status", phc.get("last_status")),
        ("phc_records", phc.get("records")),
        ("phc_status_counts", phc.get("status_counts")),
        ("phase_value_semantics", health.get("phase_value_semantics")),
        ("nearest_lidar_frame_start_minus_camera_do3_ms",
         health.get("nearest_lidar_frame_start_minus_camera_do3_ms")),
    ])
    deltas = [
        ("udp_counter_scope", "host_global"),
        ("mac_counter_scope", "eth1_driver_ethtool"),
        ("aravis_requested_socket_buffer_bytes",
         end.get("aravis_requested_socket_buffer_bytes") or
         start.get("aravis_requested_socket_buffer_bytes")),
        ("net_core_rmem_max",
         end.get("net_core_rmem_max") or start.get("net_core_rmem_max")),
        ("net_core_rmem_default",
         end.get("net_core_rmem_default") or
         start.get("net_core_rmem_default")),
        ("link_mtu", end.get("link_mtu") or start.get("link_mtu")),
        ("link_max_mtu",
         end.get("link_max_mtu") or start.get("link_max_mtu")),
    ]
    for key in sorted(set(start) | set(end)):
        if not (re.fullmatch(r"(?:rx|tx|collisions|carrier).*", key) or
                key in ("UdpInErrors", "UdpRcvbufErrors",
                        "mmc_rx_fifo_overflow")):
            continue
        before = start.get(key)
        after = end.get(key)
        delta = None
        reset = None
        if (before is not None and after is not None and
                before.isdigit() and after.isdigit()):
            before_number = int(before)
            after_number = int(after)
            reset = after_number < before_number
            if not reset:
                delta = after_number - before_number
        deltas.extend([
            (f"{key}.start", before),
            (f"{key}.end", after),
            (f"{key}.delta", delta),
            (f"{key}.counter_reset", reset),
        ])
    _section(lines, "camera_network_eth1", deltas)
    unique_faults = [
        fault for fault in health_faults
        if not any(fault == error or fault in error
                   for error in validation_errors)
    ]
    details = validation_errors + unique_faults + log_errors
    total_error_count = (len(validation_errors) + len(unique_faults) +
                         log_error_count)
    _section(lines, "errors", [
        ("validation_error_count", len(validation_errors)),
        ("health_fault_count", len(health_faults)),
        ("log_error_finding_count", log_error_count),
    ] + [(f"detail_{index:03d}", detail)
         for index, detail in enumerate(details[:DETAIL_LIMIT], 1)] + [
        ("details_truncated", total_error_count > DETAIL_LIMIT),
    ])
    _section(lines, "warnings", [
        ("warning_count", len(warnings)),
    ] + [(f"detail_{index:03d}", detail)
         for index, detail in enumerate(warnings[:DETAIL_LIMIT], 1)] + [
        ("details_truncated", len(warnings) > DETAIL_LIMIT),
    ])
    evidence = []
    for relative in (
        "session_context.env", "manifest.txt", "shutdown_result.env",
        "VALIDATION_PENDING",
        "preflight.log", "health.json", "validation.json",
        "validation.log", "rosbag_info.txt", "logs/run.log",
        "logs/camera.log", "logs/lidar.log", "logs/imu.log",
        "logs/gnss.log", "logs/guard.log",
        "logs/rosbag.log", "logs/phc_health.log",
        "logs/camera_network_start.log", "logs/camera_network_end.log",
        "logs/camera_network_start.env", "logs/camera_network_end.env",
    ):
        evidence.append((relative, "present" if (session / relative).is_file()
                         else "missing"))
    _section(lines, "evidence", evidence)
    _section(lines, "summary_generation", [
        ("diagnostic_count", len(notes)),
    ] + [(f"detail_{index:03d}", item)
         for index, item in enumerate(notes, 1)])
    return "\n".join(lines) + "\n"


def write_summary(session, output=None):
    session = Path(session).resolve(strict=True)
    if not session.is_dir():
        raise ValueError(f"session is not a directory: {session}")
    output_path = Path(output) if output else session / "run_summary.log"
    output_path = output_path.resolve(strict=False)
    if output_path.parent != session:
        raise ValueError("summary output must be directly inside the session")
    fd, temporary = tempfile.mkstemp(
        prefix=".run_summary.", suffix=".tmp", dir=session, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(build_summary(session))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    print(write_summary(args.session, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
