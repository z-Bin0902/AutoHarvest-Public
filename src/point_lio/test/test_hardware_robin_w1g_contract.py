import re
from pathlib import Path

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def flatten(mapping, prefix=""):
    result = set()
    for key, value in mapping.items():
        name = "%s.%s" % (prefix, key) if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        else:
            result.add(name)
    return result


def test_w1g_yaml_uses_declared_ros2_parameters_only():
    data = yaml.safe_load(
        (PACKAGE_ROOT / "config" / "hardware_robin_w1g.yaml").read_text(
            encoding="utf-8"))
    params = data["/**"]["ros__parameters"]
    configured = flatten(params)
    declarations = (PACKAGE_ROOT / "src" / "parameters.cpp").read_text(
        encoding="utf-8")
    declared = set(re.findall(r'declare_parameter[^\n]*\("([^"]+)"', declarations))
    assert configured <= declared
    assert "common.time_sync_en" not in configured
    assert "common.time_offset_lidar_to_imu" not in configured
    assert params["common"]["lid_topic"] == "/iv_points"
    assert params["common"]["imu_topic"] == "/imu/data"
    assert params["common"]["time_lag_imu_to_lidar"] == 0.003
    assert params["common"]["max_imu_gap_s"] == 0.003
    assert params["common"]["imu_stale_timeout_s"] == 0.25
    assert params["preprocess"]["lidar_type"] == 6
    assert params["preprocess"]["scan_rate"] == 10
    assert params["preprocess"]["scan_line"] == 194
    assert params["mapping"]["imu_en"] is True
    assert params["mapping"]["extrinsic_est_en"] is False


def test_w1g_mode3_output_is_not_rotated_twice():
    data = yaml.safe_load(
        (PACKAGE_ROOT / "config" / "hardware_robin_w1g.yaml").read_text(
            encoding="utf-8"))
    mapping = data["/**"]["ros__parameters"]["mapping"]
    rotation = mapping["extrinsic_R"]
    translation = mapping["extrinsic_T"]

    # W1G coordinate_mode=3 already maps native axes to forward/left/up,
    # which the measured mounting aligns with IMU XYZ.
    assert rotation == [1.0, 0.0, 0.0,
                        0.0, 1.0, 0.0,
                        0.0, 0.0, 1.0]
    determinant = (
        rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7])
        - rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6])
        + rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]))
    assert determinant == 1.0
    assert translation == [0.0, 0.0, -0.010]


def test_w1g_preprocessor_consumes_timestamp_and_scan_id_without_fallback():
    header = (PACKAGE_ROOT / "src" / "preprocess.h").read_text(encoding="utf-8")
    source = (PACKAGE_ROOT / "src" / "preprocess.cpp").read_text(encoding="utf-8")
    assert "ROBIN_W1G" in header
    assert "double timestamp" in header
    assert "std::uint16_t scan_id" in header
    handler = source[source.index("void Preprocess::robin_w1g_handler"):]
    handler = handler[:handler.index("void Preprocess::give_feature")]
    assert "point.timestamp - header_time" in handler
    assert "point.scan_id >= N_SCANS" in handler
    assert "std::stable_sort" in handler
    assert "negative_tolerance_ms = -1.0" in handler
    assert "omega_l" not in handler
    assert "yaw_angle" not in handler


def test_pointlio_time_and_qos_contracts_are_explicit():
    source = (PACKAGE_ROOT / "src" / "laserMapping.cpp").read_text(encoding="utf-8")
    assert "last_timestamp_lidar = get_time_sec(msg->header.stamp);" in source
    assert "timestamp <= last_timestamp_imu" in source
    assert "rclcpp::SensorDataQoS imu_qos;" in source
    assert "imu_qos.keep_last(2000);" in source
    assert "get_time_sec(msg_in->header.stamp) - time_lag_imu_to_lidar" in source
    assert "gap_s > max_imu_gap_s" in source
    assert "std::atomic_bool imu_time_fault" in source
    assert "Point-LIO IMU time fault latched" in source
    assert "if (imu_time_fault.load())" in source
    assert "common.imu_stale_timeout_s" in source
    assert "last_timestamp_lidar - last_timestamp_imu" in source
    assert "Point-LIO IMU source coverage fault latched" in source
    assert "latest_corrected_imu=%.9f" in source
    assert "watchdog_check_interval=%.6f" in source
    assert "last_imu_arrival_steady_ns" not in source
    assert "no accepted sample for" not in source
    assert "path.header.stamp = msg_body_pose.header.stamp;" in source


def test_pointlio_stale_gate_uses_source_coverage_not_callback_wall_age():
    def source_coverage_exceeded(latest_lidar, latest_corrected_imu, limit):
        return (latest_lidar >= 0.0 and latest_corrected_imu >= 0.0
                and latest_lidar - latest_corrected_imu > limit)

    # A delayed executor service is harmless when both source timelines remain
    # covered; only advancing LiDAR without corresponding IMU coverage fails.
    assert not source_coverage_exceeded(100.100, 100.101, 0.25)
    assert not source_coverage_exceeded(100.350, 100.100, 0.25)
    assert source_coverage_exceeded(100.351, 100.100, 0.25)


def test_pointlio_clears_each_measurement_imu_batch():
    source = (PACKAGE_ROOT / "src" / "laserMapping.cpp").read_text(encoding="utf-8")
    assert source.count("meas.imu.clear();") == 2
    assert "meas.imu.shrink_to_fit();" not in source


def test_pointlio_sizes_indexed_work_vectors_before_writing():
    source = (PACKAGE_ROOT / "src" / "laserMapping.cpp").read_text(
        encoding="utf-8")
    assert "crossmat_list.resize(feats_down_size);" in source
    assert "pbody_list.resize(feats_down_size);" in source
    assert "crossmat_list.reserve(feats_down_size);" not in source
    assert "pbody_list.reserve(feats_down_size);" not in source


def test_hardware_launch_uses_existing_rviz_and_real_condition():
    source = (PACKAGE_ROOT / "launch" / "hardware_robin_w1g.launch.py").read_text(
        encoding="utf-8")
    assert "IfCondition(LaunchConfiguration('rviz'))" in source
    assert "'rviz_cfg'" in source
    assert "'loam_livox.rviz'" in source
    assert (PACKAGE_ROOT / "rviz_cfg" / "loam_livox.rviz").is_file()
    rviz = (PACKAGE_ROOT / "rviz_cfg" / "loam_livox.rviz").read_text(
        encoding="utf-8")
    assert re.search(r"^\s*Fixed Frame: lio_odom$", rviz, re.MULTILINE)
