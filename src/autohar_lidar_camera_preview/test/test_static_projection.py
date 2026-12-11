from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))
from autohar_lidar_camera_preview.static_projection import (
    Frame, camera_transform, export_candidate, load_dataset,
    pick_projected, project_frame,
)


def config():
    return {
        "calibration_state": "uncalibrated_nominal_preview_only",
        "intrinsics_source": "test_nominal",
        "r_camera_lidar": [0., -1., 0., 0., 0., -1., 1., 0., 0.],
        "camera_center_in_lidar_m": [0., 0., 0.],
        "t_camera_lidar_m": [0., 0., 0.],
        "fx": 100., "fy": 100., "cx": 50., "cy": 50.,
        "distortion_coefficients": [0.] * 5,
        "min_camera_depth_m": .5, "max_camera_depth_m": 100.,
        "color_min_range_m": 1., "color_max_range_m": 70., "color_range_step_m": .2,
        "expected_image_width": 100, "expected_image_height": 100,
        "expected_camera_frame": "camera_optical_link",
        "expected_lidar_frame": "lidar_link", "max_pair_delta_s": .06,
    }


def frame():
    xyz = np.array([[5., 0., 0.], [10., 0., 0.], [-2., 0., 0.], [5., -1., 0.]])
    fields = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"),
                                      ("z", "<f4"), ("intensity", "<f4")])
    for i, name in enumerate(["x", "y", "z"]):
        fields[name] = xyz[:, i]
    fields["intensity"] = [11, 22, 33, 44]
    return Frame(961, np.zeros((100, 100, 3), dtype=np.uint8),
                 xyz, fields, 1_000_000_000, 1_025_000_000)


def test_zero_correction_and_camera_center_projection():
    cfg, f = config(), frame()
    rotation, translation = camera_transform(cfg, [0, 0, 0], [0, 1, 0])
    np.testing.assert_allclose(rotation, np.array(cfg["r_camera_lidar"]).reshape(3, 3))
    np.testing.assert_allclose(rotation @ np.array([0, 1, 0]) + translation, 0)
    pixels, _, indices = project_frame(f, cfg, rotation, translation)
    assert pixels[np.flatnonzero(indices == 0)[0]].tolist() == [70, 50]


def test_camera_yaw_has_physical_sign_and_proper_rotation():
    cfg, f = config(), frame()
    rotation, translation = camera_transform(cfg, [0, 0, 10], [0, 0, 0])
    pixels, _, indices = project_frame(f, cfg, rotation, translation)
    # Camera turns left (+LiDAR Z); the old forward target appears to the right.
    assert pixels[np.flatnonzero(indices == 0)[0]].tolist() == [68, 50]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)


def test_occlusion_picking_and_raw_metadata():
    cfg, f = config(), frame()
    rotation, translation = camera_transform(cfg, [0, 0, 0], [0, 0, 0])
    pixels, depths, indices = project_frame(f, cfg, rotation, translation)
    assert set(indices) == {0, 3}  # Far duplicate and point behind camera are absent.
    selected = pick_projected(pixels, depths, indices, 50, 50)
    assert selected == 0
    assert f.point_details(selected)["intensity"] == 11
    assert pick_projected(pixels, depths, indices, 0, 0) is None


def test_export_preserves_candidate_status_and_uses_adjusted_transform(tmp_path):
    cfg, f = config(), frame()
    saved = export_candidate(tmp_path, [f], cfg, [1, 2, 3], [0, 0, -.125],
                             status="INVALID")
    result = yaml.safe_load((saved / "candidate.yaml").read_text())
    assert result["validated"] is False
    assert result["calibration_state"] == "uncalibrated_manual_candidate"
    assert result["source_validity"] == "INVALID"
    r, t = camera_transform(cfg, [1, 2, 3], [0, 0, -.125])
    np.testing.assert_allclose(result["r_camera_lidar"], r.reshape(-1))
    np.testing.assert_allclose(result["t_camera_lidar_m"], t)
    assert cv2.imread(str(saved / "overlay_961s.png")).shape == f.image.shape
    assert cfg["camera_center_in_lidar_m"] == [0., 0., 0.]


def write_cdr_dataset(path):
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image, PointCloud2, PointField

    cfg = config()
    (path / "nominal_parameters.yaml").write_text(yaml.safe_dump(cfg))
    (path / "report.json").write_text(json.dumps({"pairs": [{"target_s": 961}]}))
    image = Image()
    image.header.frame_id = "camera_optical_link"
    image.header.stamp.sec = 1
    image.width = image.height = 100
    image.encoding = "bgr8"
    image.step = 300
    image.data = bytes(30000)
    (path / "camera_961s.cdr").write_bytes(serialize_message(image))
    cloud = PointCloud2()
    cloud.header.frame_id = "lidar_link"
    cloud.header.stamp.sec = 1
    cloud.header.stamp.nanosec = 25000000
    cloud.width = 2
    cloud.height = 2
    cloud.point_step = 16
    cloud.row_step = 40
    cloud.fields = [PointField(name=name, offset=i * 4,
                              datatype=PointField.FLOAT32, count=1)
                    for i, name in enumerate(["x", "y", "z", "intensity"])]
    data = bytearray(80)
    values = np.ndarray((2, 2, 4), dtype="<f4", buffer=data, strides=(40, 16, 4))
    values[:] = [[[5, 0, 0, 11], [6, 0, 0, 12]],
                 [[7, 0, 0, 13], [8, 0, 0, 14]]]
    cloud.data = bytes(data)
    (path / "cloud_961s.cdr").write_bytes(serialize_message(cloud))
    return cloud


def test_cdr_loader_keeps_metadata_with_organized_cloud_row_padding(tmp_path):
    write_cdr_dataset(tmp_path)
    frames, cfg, status = load_dataset(tmp_path)
    assert len(frames) == 1
    np.testing.assert_allclose(frames[0].xyz[:, 0], [5, 6, 7, 8])
    assert frames[0].point_details(2)["intensity"] == 13
    assert frames[0].cloud_stamp_ns - frames[0].image_stamp_ns == 25000000


@pytest.mark.parametrize("fault", ["frame", "timestamp"])
def test_cdr_loader_rejects_mismatched_pair(tmp_path, fault):
    from rclpy.serialization import serialize_message
    cloud = write_cdr_dataset(tmp_path)
    if fault == "frame":
        cloud.header.frame_id = "wrong_axes"
    else:
        cloud.header.stamp.nanosec = 99000000
    (tmp_path / "cloud_961s.cdr").write_bytes(serialize_message(cloud))
    with pytest.raises(ValueError):
        load_dataset(tmp_path)


def test_nonfinite_geometry_rejected():
    with pytest.raises(ValueError):
        camera_transform(config(), [0, np.nan, 0], [0, 0, 0])


def test_adopted_mount_extrinsics_and_shared_pitch_cancel():
    from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry
    mount = load_mount_geometry(Path(__file__).parents[1] / "config/rigid_mount.yaml")
    r_cl = np.array(mount["r_camera_lidar"]).reshape(3, 3)
    t_cl = np.array(mount["t_camera_lidar_m"])
    c_l = np.array(mount["camera_center_in_lidar_m"])
    r_ref_l = np.array(mount["r_reference_lidar"]).reshape(3, 3)
    # Revised frame 1244 export, in LiDAR-to-optical direction.
    expected = [[-.005576797, -.999686673,  .024401959, -.010202215],
                [ .049599453, -.024648831, -.998464987, -.122846983],
                [ .998753620, -.004357912,  .049721374,  .052101185]]
    np.testing.assert_allclose(c_l, [-.046, -.013, -.125], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.column_stack((r_cl, t_cl)), expected, rtol=0, atol=6e-10)
    np.testing.assert_allclose(r_cl @ c_l + t_cl, 0, atol=1e-15)
    # Current installation (2026-10-08): the assembly pitches down 13 deg (previously 27 deg).
    pitch = np.deg2rad(13)
    np.testing.assert_allclose(r_ref_l @ [1, 0, 0], [np.cos(pitch), 0, -np.sin(pitch)], atol=1e-12)
    # Both physical sensors share the mounting rotation. It cancels from R_CL.
    r_ref_c = r_ref_l @ r_cl.T
    np.testing.assert_allclose(r_ref_c.T @ r_ref_l, r_cl, atol=1e-12)
    p_l = np.array([[5, 1, -1], [8, -2, .3], [1, 0, 0.]])
    p_ref = p_l @ r_ref_l.T
    c_ref = r_ref_l @ c_l
    direct = p_l @ r_cl.T + t_cl
    through_reference = (p_ref - c_ref) @ r_ref_c
    np.testing.assert_allclose(through_reference, direct, atol=1e-12)


@pytest.mark.parametrize("profile", [
    None,
    "pkg_harvester_walk_runtime/config/sensors.json",
    "autohar_semantic_mapping/config/run.json",
    "autohar_semantic_mapping/config/turn.json",
])
def test_runtime_profiles_share_the_configured_mount(profile):
    from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry, projection_parameters
    root = Path(__file__).parents[1]
    mount = load_mount_geometry(root / "config/rigid_mount.yaml")
    if profile is None:
        params = yaml.safe_load((root / "config/nominal_8mm_1624x1240.yaml").read_text())["/**"]["ros__parameters"]
    else:
        params = json.loads((root.parent / profile).read_text())["projection"]
    for key, value in projection_parameters(mount).items():
        if isinstance(value, list):
            np.testing.assert_allclose(params[key], value, rtol=0, atol=1e-12)
        else:
            assert params[key] == value
