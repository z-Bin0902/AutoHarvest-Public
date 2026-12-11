"""Rigid mount geometry shared by replay and static inspection."""
from pathlib import Path

import numpy as np
import yaml


FLU_TO_OPTICAL = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


def rotation_rpy_deg(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("Mount RPY must be three finite angles in degrees.")
    roll, pitch, yaw = np.radians(values)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_mount_geometry(path):
    geometry = yaml.safe_load(Path(path).read_text())
    if geometry.get("schema_version") != 1:
        raise ValueError("Unsupported rigid mount geometry schema.")
    center = np.asarray(geometry["camera_center_in_lidar_m"], dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Camera center must be a finite LiDAR-frame 3-vector.")
    rotation = FLU_TO_OPTICAL @ rotation_rpy_deg(
        geometry["camera_relative_rpy_deg"]).T
    geometry["r_camera_lidar"] = rotation.reshape(-1).tolist()
    geometry["t_camera_lidar_m"] = (-(rotation @ center)).tolist()
    reference_rotation = rotation_rpy_deg(geometry["lidar_mount_rpy_deg"])
    geometry["r_reference_lidar"] = reference_rotation.reshape(-1).tolist()
    bracket = geometry.get("physical_bracket_reference")
    if bracket is not None:
        if bracket.get("axes") != "parallel_to_lidar":
            raise ValueError("Physical bracket axes must be parallel to the LiDAR frame.")
        lidar_origin = np.asarray(bracket["lidar_origin_m"], dtype=float)
        if lidar_origin.shape != (3,) or not np.all(np.isfinite(lidar_origin)):
            raise ValueError("Bracket-to-LiDAR origin must be a finite 3-vector.")
        # Position vectors FROM the physical pivot, expressed in reference
        # axes. The existing display frame remains at the LiDAR origin.
        geometry["lidar_origin_from_bracket_in_reference_m"] = (
            reference_rotation @ lidar_origin).tolist()
        geometry["camera_origin_from_bracket_in_reference_m"] = (
            reference_rotation @ (lidar_origin + center)).tolist()
    return geometry


def projection_parameters(geometry):
    return {
        "extrinsics_source": geometry["geometry_source"],
        "expected_lidar_frame": geometry["lidar_frame_id"],
        "expected_camera_frame": geometry["camera_frame_id"],
        "camera_center_in_lidar_m": geometry["camera_center_in_lidar_m"],
        "r_camera_lidar": geometry["r_camera_lidar"],
        "t_camera_lidar_m": geometry["t_camera_lidar_m"],
    }
