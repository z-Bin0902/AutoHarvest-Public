"""Offline inspection of original CDR pairs; candidate geometry stays separate."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .mount_geometry import rotation_rpy_deg
from .projection import (
    _structured_dtype, decode_point_cloud, nearest_per_pixel, add_range_legend,
    paint_depth_points, project_points, validate_nominal_geometry,
)


@dataclass
class Frame:
    target_s: float
    image: np.ndarray
    xyz: np.ndarray
    fields: np.ndarray
    image_stamp_ns: int
    cloud_stamp_ns: int

    @property
    def label(self):
        return "%02d:%02d" % divmod(int(self.target_s), 60)

    def point_details(self, index):
        return {name: self.fields[name][index].item()
                for name in self.fields.dtype.names}


def stamp_ns(message):
    return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec


def load_dataset(directory):
    # Deserialization needs ROS message libraries, but never starts a ROS node.
    from cv_bridge import CvBridge
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, PointCloud2

    directory = Path(directory).resolve()
    report = json.loads((directory / "report.json").read_text())
    config = yaml.safe_load((directory / "nominal_parameters.yaml").read_text())
    if config.get("calibration_state") != "uncalibrated_nominal_preview_only":
        raise ValueError("This viewer requires the nominal diagnostic dataset.")
    if not np.array_equal(config.get("distortion_coefficients"), np.zeros(5)):
        raise ValueError("This viewer uses fixed nominal K and zero distortion.")
    validate_nominal_geometry(config["r_camera_lidar"],
                              config["camera_center_in_lidar_m"],
                              config["t_camera_lidar_m"])
    frames = []
    bridge = CvBridge()
    for pair in report["pairs"]:
        sec = float(pair["target_s"])
        if not np.isfinite(sec) or sec < 0 or sec != int(sec):
            raise ValueError("Dataset frame offsets must be nonnegative integers.")
        tag = "%ds" % sec
        image = deserialize_message(
            (directory / ("camera_" + tag + ".cdr")).read_bytes(), Image)
        cloud = deserialize_message(
            (directory / ("cloud_" + tag + ".cdr")).read_bytes(), PointCloud2)
        if (image.header.frame_id != config["expected_camera_frame"]
                or cloud.header.frame_id != config["expected_lidar_frame"]):
            raise ValueError("CDR frame_id differs from the projection convention.")
        if (image.width != config["expected_image_width"]
                or image.height != config["expected_image_height"]):
            raise ValueError("Image resolution differs from fixed intrinsics.")
        if abs(stamp_ns(cloud) - stamp_ns(image)) > config["max_pair_delta_s"] * 1e9:
            raise ValueError("CDR pair exceeds the diagnostic timestamp window.")
        xyz, _ = decode_point_cloud(
            cloud.data, cloud.fields, cloud.point_step, cloud.row_step,
            cloud.width, cloud.height, cloud.is_bigendian)
        dtype = _structured_dtype(cloud.fields, cloud.point_step, cloud.is_bigendian)
        fields = np.ndarray(
            (cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
            strides=(cloud.row_step, cloud.point_step)).reshape(-1).copy()
        frames.append(Frame(sec, bridge.imgmsg_to_cv2(image, "bgr8").copy(),
                            xyz, fields, stamp_ns(image), stamp_ns(cloud)))
    if not frames:
        raise ValueError("Dataset has no CDR pairs.")
    source = Path(report.get("session", ""))
    status = "INVALID" if (source / "INVALID").is_file() else "NOT REVALIDATED"
    return frames, config, status


def camera_transform(config, rpy_deg, center_lidar_m):
    """Rotate the camera mounting axes in LiDAR FLU, then invert to project.

    R_delta = Rz(yaw) Ry(pitch) Rx(roll).
    R_camera_lidar = R_nominal @ R_delta.T; t = -R_camera_lidar @ C_lidar.
    """
    rpy = np.asarray(rpy_deg, dtype=float)
    center = np.asarray(center_lidar_m, dtype=float)
    if rpy.shape != (3,) or center.shape != (3,) or not (
            np.all(np.isfinite(rpy)) and np.all(np.isfinite(center))):
        raise ValueError("Rotation and camera center must be finite 3-vectors.")
    rotation = np.asarray(config["r_camera_lidar"]).reshape(3, 3) @ rotation_rpy_deg(rpy).T
    return rotation, -(rotation @ center)


def project_frame(frame, config, rotation, translation):
    height, width = frame.image.shape[:2]
    pixels, depths, indices = project_points(
        frame.xyz, rotation, translation,
        config["fx"], config["fy"], config["cx"], config["cy"], width, height,
        config["min_camera_depth_m"], config["max_camera_depth_m"])
    keep = nearest_per_pixel(pixels, depths, width)
    return pixels[keep], depths[keep], indices[keep]


def render_frame(frame, config, rotation, translation, radius=0, opacity=0.9,
                 show_points=True, status="NOT REVALIDATED"):
    if radius not in (0, 1, 2) or not 0 <= opacity <= 1:
        raise ValueError("Use a 1/3/5 pixel dot and opacity between zero and one.")
    pixels, depths, indices = project_frame(frame, config, rotation, translation)
    image = frame.image.copy()
    if show_points:
        overlay = image.copy()
        paint_depth_points(
            overlay, pixels, depths, np.linalg.norm(frame.xyz[indices], axis=1),
            radius, config["color_min_range_m"], config["color_max_range_m"],
            config["color_range_step_m"], "bgr8", config.get("color_scheme", "gradient"))
        image = cv2.addWeighted(overlay, opacity, image, 1 - opacity, 0)
        if config.get("color_scheme") in ("contrast_bands", "gradient_enhanced"):
            add_range_legend(image, "bgr8", config["color_min_range_m"],
                             config["color_max_range_m"], config["color_range_step_m"],
                             config["color_scheme"])
    mechanical = config.get("extrinsics_source") == "user_confirmed_rigid_mount"
    baseline = np.asarray(config["r_camera_lidar"]).reshape(3, 3)
    baseline_t = -(baseline @ np.asarray(config["camera_center_in_lidar_m"]))
    unchanged = np.allclose(rotation, baseline) and np.allclose(translation, baseline_t)
    geometry_label = "CANDIDATE EXTRINSICS"
    if unchanged and config.get("extrinsics_source"):
        geometry_label = "MECHANICAL EXTRINSICS" if mechanical else "CONFIGURED EXTRINSICS"
    caption = (geometry_label + " | NOMINAL K | %s | %s | source: %s") % (
        frame.label, "projection" if show_points else "image", status)
    for thickness, color in [(4, (0, 0, 0)), (1, (255, 255, 255))]:
        cv2.putText(image, caption, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, thickness, cv2.LINE_AA)
    return image, pixels, depths, indices


def pick_projected(pixels, depths, indices, x, y, tolerance=8):
    """Pick a visible center near the cursor; break equal distances by depth."""
    distance = np.sum((pixels - np.array([x, y])) ** 2, axis=1)
    candidates = np.flatnonzero(distance <= tolerance**2)
    if not len(candidates):
        return None
    order = np.lexsort((depths[candidates], distance[candidates]))
    return int(indices[candidates[order[0]]])


def export_candidate(directory, frames, config, rpy_deg, center_lidar_m,
                     radius=0, opacity=0.9, status="NOT REVALIDATED"):
    rotation, translation = camera_transform(config, rpy_deg, center_lidar_m)
    saved = datetime.now(timezone.utc)
    target = Path(directory) / ("candidate_" + saved.strftime("%Y%m%dT%H%M%S_%fZ"))
    target.mkdir(parents=True, exist_ok=False)
    candidate = {
        "calibration_state": "uncalibrated_manual_candidate",
        "validated": False,
        "saved_utc": saved.isoformat(),
        "source_validity": status,
        "intrinsics_source": config["intrinsics_source"],
        "extrinsics_source": config.get("extrinsics_source", "unspecified"),
        "fx": config["fx"], "fy": config["fy"],
        "cx": config["cx"], "cy": config["cy"],
        "distortion_coefficients": config["distortion_coefficients"],
        "mount_correction_rpy_deg": [float(v) for v in rpy_deg],
        "rotation_convention": "R_CL = R_nominal @ (Rz(yaw) Ry(pitch) Rx(roll)).T",
        "nominal_r_camera_lidar": config["r_camera_lidar"],
        "camera_center_in_lidar_m": [float(v) for v in center_lidar_m],
        "r_camera_lidar": rotation.reshape(-1).tolist(),
        "t_camera_lidar_m": translation.tolist(),
        "point_radius_px": radius, "opacity": opacity,
        "color_scheme": config.get("color_scheme", "gradient"),
        "color_min_range_m": config["color_min_range_m"],
        "color_max_range_m": config["color_max_range_m"],
        "color_range_step_m": config["color_range_step_m"],
        "frames": [],
    }
    for frame in frames:
        image, _, _, indices = render_frame(
            frame, config, rotation, translation, radius, opacity, status=status)
        filename = "overlay_%ds.png" % frame.target_s
        if not cv2.imwrite(str(target / filename), image):
            raise OSError("Could not write " + filename)
        candidate["frames"].append({
            "target_s": frame.target_s, "image_stamp_ns": frame.image_stamp_ns,
            "cloud_stamp_ns": frame.cloud_stamp_ns,
            "source_points": len(frame.xyz), "visible_pixels": len(indices),
            "overlay": filename,
        })
    (target / "candidate.yaml").write_text(
        yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
    return target
