#!/usr/bin/env python3
"""ROS 2 node for a visibly uncalibrated LiDAR-camera overlay preview."""

from __future__ import annotations

from collections import deque
from array import array
from dataclasses import dataclass
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2

from .projection import (
    add_preview_watermark,
    add_range_legend,
    range_color_table,
    choose_ready_cloud,
    decode_point_cloud,
    image_array_copy,
    next_image_deadline,
    paint_depth_points,
    project_points,
    range_color_bins,
    scale_image_brightness,
    validate_nominal_geometry,
)


NS_PER_S = 1_000_000_000
EXPECTED_STATE = "uncalibrated_nominal_preview_only"


def _stamp_ns(message) -> int:
    return (int(message.header.stamp.sec) * NS_PER_S
            + int(message.header.stamp.nanosec))


@dataclass(frozen=True)
class _StampedMessage:
    stamp_ns: int
    message: Any


class NominalOverlayNode(Node):
    """Pair reduced-rate replay messages and publish a nominal overlay."""

    def __init__(self):
        super().__init__("lidar_camera_nominal_preview")
        self.declare_parameter("acknowledge_uncalibrated", False)
        self.declare_parameter("invalid_diagnostic", False)
        self.declare_parameter("calibration_state", "")
        self.declare_parameter("intrinsics_source", "")
        self.declare_parameter("extrinsics_source", "")
        self.declare_parameter("image_topic", "/camera/image_color")
        self.declare_parameter("cloud_topic", "/iv_points")
        self.declare_parameter(
            "output_topic", "/camera/lidar_overlay_nominal")
        self.declare_parameter(
            "adjusted_image_topic", "/camera/image_color_adjusted")
        self.declare_parameter("publish_overlay", True)
        self.declare_parameter("publish_adjusted_image", False)
        self.declare_parameter("expected_image_width", 1624)
        self.declare_parameter("expected_image_height", 1240)
        self.declare_parameter("expected_camera_frame", "camera_optical_link")
        self.declare_parameter("expected_lidar_frame", "lidar_link")
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)
        self.declare_parameter(
            "distortion_coefficients", [0.0, 0.0, 0.0, 0.0, 0.0])
        self.declare_parameter("r_camera_lidar", [0.0] * 9)
        self.declare_parameter("camera_center_in_lidar_m", [0.0] * 3)
        self.declare_parameter("t_camera_lidar_m", [0.0] * 3)
        self.declare_parameter("min_camera_depth_m", 0.5)
        self.declare_parameter("max_camera_depth_m", 100.0)
        self.declare_parameter("color_min_range_m", 1.0)
        self.declare_parameter("color_max_range_m", 70.0)
        self.declare_parameter("color_range_step_m", 0.2)
        self.declare_parameter("color_scheme", "gradient_enhanced")
        self.declare_parameter("max_pair_delta_s", 0.06)
        self.declare_parameter("max_output_rate_hz", 10.0)
        self.declare_parameter("max_points", 80000)
        self.declare_parameter("point_stride", 1)
        self.declare_parameter("point_radius_px", 2)
        self.declare_parameter("watermark_scale", 2)
        self.declare_parameter("display_gain", 1.0)

        if not bool(self.get_parameter("acknowledge_uncalibrated").value):
            raise RuntimeError(
                "refusing to start: acknowledge_uncalibrated must be true")
        state = str(self.get_parameter("calibration_state").value)
        self.invalid_diagnostic = bool(
            self.get_parameter("invalid_diagnostic").value)
        self.publish_overlay = bool(
            self.get_parameter("publish_overlay").value)
        self.publish_adjusted_image = bool(
            self.get_parameter("publish_adjusted_image").value)
        if self.publish_overlay == self.publish_adjusted_image:
            raise RuntimeError(
                "exactly one of publish_overlay or publish_adjusted_image "
                "must be true")
        if state != EXPECTED_STATE:
            raise RuntimeError(
                "calibration_state must remain %r, got %r"
                % (EXPECTED_STATE, state))
        distortion = np.asarray(
            self.get_parameter("distortion_coefficients").value,
            dtype=np.float64,
        )
        if distortion.size != 5 or not np.all(distortion == 0.0):
            raise RuntimeError(
                "nominal preview accepts only explicit zero distortion; "
                "measured K/D belongs in the future calibrated pipeline")

        self.rotation, self.camera_center, self.translation = (
            validate_nominal_geometry(
                self.get_parameter("r_camera_lidar").value,
                self.get_parameter("camera_center_in_lidar_m").value,
                self.get_parameter("t_camera_lidar_m").value,
            )
        )
        self.fx = float(self.get_parameter("fx").value)
        self.fy = float(self.get_parameter("fy").value)
        self.cx = float(self.get_parameter("cx").value)
        self.cy = float(self.get_parameter("cy").value)
        self.width = int(self.get_parameter("expected_image_width").value)
        self.height = int(self.get_parameter("expected_image_height").value)
        self.min_depth_m = float(
            self.get_parameter("min_camera_depth_m").value)
        self.max_depth_m = float(
            self.get_parameter("max_camera_depth_m").value)
        self.color_min_range_m = float(
            self.get_parameter("color_min_range_m").value)
        self.color_max_range_m = float(
            self.get_parameter("color_max_range_m").value)
        self.color_range_step_m = float(
            self.get_parameter("color_range_step_m").value)
        if not (self.fx > 0.0 and self.fy > 0.0
                and self.width > 0 and self.height > 0
                and 0.0 <= self.min_depth_m < self.max_depth_m):
            raise RuntimeError("invalid nominal camera model")
        self.color_scheme = str(self.get_parameter("color_scheme").value)
        # Color range is measured at the LiDAR, independently of camera Z.
        # Validate the same fixed scale used by both replay quality modes.
        try:
            range_color_bins(
                np.empty(0), self.color_min_range_m,
                self.color_max_range_m, self.color_range_step_m)
            range_color_table(self.color_min_range_m, self.color_max_range_m,
                              self.color_range_step_m, self.color_scheme)
        except ValueError as exc:
            raise RuntimeError("invalid LiDAR range color scale: %s" % exc) from exc

        pair_delta_s = float(self.get_parameter("max_pair_delta_s").value)
        output_rate_hz = float(
            self.get_parameter("max_output_rate_hz").value)
        if not (0.0 < pair_delta_s <= 0.5 and 0.1 <= output_rate_hz <= 10.0):
            raise RuntimeError("pair delta or output rate is outside safe bounds")
        self.max_pair_delta_ns = int(pair_delta_s * NS_PER_S)
        self.output_period_ns = int(NS_PER_S / output_rate_hz)

        self.max_points = int(self.get_parameter("max_points").value)
        self.point_stride = int(self.get_parameter("point_stride").value)
        self.point_radius_px = int(
            self.get_parameter("point_radius_px").value)
        self.watermark_scale = int(
            self.get_parameter("watermark_scale").value)
        self.display_gain = float(
            self.get_parameter("display_gain").value)
        if not (1 <= self.max_points <= 500000
                and 1 <= self.point_stride <= 100
                and 0 <= self.point_radius_px <= 8
                and 1 <= self.watermark_scale <= 4
                and np.isfinite(self.display_gain)
                and 0.05 <= self.display_gain <= 4.0):
            raise RuntimeError(
                "point, watermark or display gain parameters are unsafe")

        self.expected_camera_frame = str(
            self.get_parameter("expected_camera_frame").value)
        self.expected_lidar_frame = str(
            self.get_parameter("expected_lidar_frame").value)
        image_topic = str(self.get_parameter("image_topic").value)
        cloud_topic = str(self.get_parameter("cloud_topic").value)
        output_topic = str(self.get_parameter("output_topic").value)
        adjusted_image_topic = str(
            self.get_parameter("adjusted_image_topic").value)
        if not all((image_topic, cloud_topic, output_topic,
                    adjusted_image_topic,
                    self.expected_camera_frame, self.expected_lidar_frame)):
            raise RuntimeError("topics and expected frame IDs must be non-empty")
        if adjusted_image_topic in (image_topic, output_topic):
            raise RuntimeError(
                "adjusted image topic must differ from input and overlay")

        self._images = deque(maxlen=4)
        self._clouds = deque(maxlen=8)
        self._last_enqueued_image_ns = -1
        self._next_image_due_ns = -1
        self._last_cloud_ns = -1
        self._published = 0
        self._adjusted_published = 0
        self._dropped_pair = 0
        self._publisher = None
        self._adjusted_publisher = None
        if self.publish_overlay:
            self._publisher = self.create_publisher(
                Image, output_topic, qos_profile_sensor_data)
        if self.publish_adjusted_image:
            self._adjusted_publisher = self.create_publisher(
                Image, adjusted_image_topic, qos_profile_sensor_data)
        self._image_subscription = self.create_subscription(
            Image, image_topic, self._on_image, qos_profile_sensor_data)
        self._cloud_subscription = None
        if self.publish_overlay:
            self._cloud_subscription = self.create_subscription(
                PointCloud2, cloud_topic, self._on_cloud,
                qos_profile_sensor_data)

        self.get_logger().warn(
            "UNCALIBRATED NOMINAL STATIC-ONLY preview enabled; "
            "this node publishes no TF and does not generate or replace "
            "CameraInfo. R/t source=%s; "
            "camera center estimate in LiDAR FLU=%s; display_gain=%.3f; "
            "viewer_mode=%s; color_range=%.3f..%.3fm step=%.3fm"
            % (str(self.get_parameter("extrinsics_source").value),
               self.camera_center.tolist(), self.display_gain,
               "overlay" if self.publish_overlay else "adjusted",
               self.color_min_range_m, self.color_max_range_m,
               self.color_range_step_m))

    def _on_image(self, message: Image):
        stamp_ns = _stamp_ns(message)
        if stamp_ns <= 0:
            self.get_logger().warn(
                "image with zero/negative timestamp ignored",
                throttle_duration_sec=5.0)
            return
        if (self._last_enqueued_image_ns >= 0
                and stamp_ns <= self._last_enqueued_image_ns):
            self.get_logger().warn(
                "non-monotonic image timestamp ignored",
                throttle_duration_sec=5.0)
            return
        deadline = next_image_deadline(
            stamp_ns, self._next_image_due_ns, self.output_period_ns)
        if deadline is None:
            return
        self._next_image_due_ns = deadline
        self._last_enqueued_image_ns = stamp_ns
        if self._adjusted_publisher is not None:
            self._publish_adjusted_image(message)
        if self.publish_overlay:
            self._images.append(_StampedMessage(stamp_ns, message))
            self._try_pair()

    def _publish_adjusted_image(self, image_message: Image):
        if (int(image_message.width) != self.width
                or int(image_message.height) != self.height):
            self.get_logger().error(
                "adjusted image geometry mismatch: got %dx%d, expected %dx%d"
                % (image_message.width, image_message.height,
                   self.width, self.height),
                throttle_duration_sec=5.0)
            return
        if str(image_message.header.frame_id) != self.expected_camera_frame:
            self.get_logger().error(
                "adjusted image frame mismatch: got %r, expected %r"
                % (image_message.header.frame_id,
                   self.expected_camera_frame),
                throttle_duration_sec=5.0)
            return
        encoding = str(image_message.encoding).lower()
        try:
            storage, image = image_array_copy(
                image_message.data,
                image_message.height,
                image_message.width,
                image_message.step,
                encoding,
            )
            scale_image_brightness(image, self.display_gain)
        except ValueError as exc:
            self.get_logger().error(
                "adjusted image input rejected: %s" % exc,
                throttle_duration_sec=5.0)
            return

        output = Image()
        output.header.stamp.sec = int(image_message.header.stamp.sec)
        output.header.stamp.nanosec = int(image_message.header.stamp.nanosec)
        output.header.frame_id = str(image_message.header.frame_id)
        output.height = int(image_message.height)
        output.width = int(image_message.width)
        output.encoding = str(image_message.encoding)
        output.is_bigendian = int(image_message.is_bigendian)
        output.step = int(image_message.step)
        # Typed arrays use the ROS message fast path, avoiding Python checks
        # of each of the ~6 million bytes. The array owns a copy of storage.
        output.data = array("B", storage.tobytes())
        self._adjusted_publisher.publish(output)
        self._adjusted_published += 1
        if self._adjusted_published == 1 or self._adjusted_published % 20 == 0:
            self.get_logger().info(
                "published gain-adjusted image %d: display_gain=%.3f"
                % (self._adjusted_published, self.display_gain))

    def _on_cloud(self, message: PointCloud2):
        stamp_ns = _stamp_ns(message)
        if stamp_ns <= self._last_cloud_ns:
            self.get_logger().warn(
                "non-monotonic LiDAR scan timestamp ignored",
                throttle_duration_sec=5.0)
            return
        self._last_cloud_ns = stamp_ns
        self._clouds.append(_StampedMessage(stamp_ns, message))
        self._try_pair()

    def _try_pair(self):
        while self._images and self._clouds:
            image = self._images[0]
            cloud_stamps = [item.stamp_ns for item in self._clouds]
            decision = choose_ready_cloud(
                image.stamp_ns, cloud_stamps, self.max_pair_delta_ns)
            if decision.state == "wait":
                return
            self._images.popleft()
            if decision.state == "drop":
                self._dropped_pair += 1
                self.get_logger().warn(
                    "nominal preview image dropped: nearest LiDAR scan-start "
                    "delta %.3f ms exceeds %.3f ms (%d total)"
                    % (float(decision.delta_ns) / 1.0e6,
                       self.max_pair_delta_ns / 1.0e6,
                       self._dropped_pair),
                    throttle_duration_sec=2.0)
                cutoff = image.stamp_ns - self.max_pair_delta_ns
                while self._clouds and self._clouds[0].stamp_ns < cutoff:
                    self._clouds.popleft()
                continue
            cloud_index = int(decision.cloud_index)
            cloud = self._clouds[cloud_index]
            for _ in range(cloud_index + 1):
                self._clouds.popleft()
            self._publish_overlay(
                image.message, cloud.message, int(decision.delta_ns))

    def _publish_overlay(
        self,
        image_message: Image,
        cloud_message: PointCloud2,
        delta_ns: int,
    ):
        if (int(image_message.width) != self.width
                or int(image_message.height) != self.height):
            self.get_logger().error(
                "image geometry mismatch: got %dx%d, expected %dx%d; "
                "nominal K is not auto-scaled"
                % (image_message.width, image_message.height,
                   self.width, self.height),
                throttle_duration_sec=5.0)
            return
        if str(image_message.header.frame_id) != self.expected_camera_frame:
            self.get_logger().error(
                "camera frame mismatch: got %r, expected %r"
                % (image_message.header.frame_id,
                   self.expected_camera_frame),
                throttle_duration_sec=5.0)
            return
        if str(cloud_message.header.frame_id) != self.expected_lidar_frame:
            self.get_logger().error(
                "LiDAR frame mismatch: got %r, expected %r"
                % (cloud_message.header.frame_id,
                   self.expected_lidar_frame),
                throttle_duration_sec=5.0)
            return
        encoding = str(image_message.encoding).lower()
        try:
            xyz, timestamps = decode_point_cloud(
                cloud_message.data,
                cloud_message.fields,
                cloud_message.point_step,
                cloud_message.row_step,
                cloud_message.width,
                cloud_message.height,
                cloud_message.is_bigendian,
            )
            storage, image = image_array_copy(
                image_message.data,
                image_message.height,
                image_message.width,
                image_message.step,
                encoding,
            )
        except ValueError as exc:
            self.get_logger().error(
                "preview input rejected: %s" % exc,
                throttle_duration_sec=5.0)
            return

        point_span_ms = None
        if timestamps is not None:
            valid_timestamps = timestamps[np.isfinite(timestamps)]
            if valid_timestamps.size:
                point_span_ms = float(
                    (np.max(valid_timestamps) - np.min(valid_timestamps))
                    * 1000.0)

        selection = np.arange(0, len(xyz), self.point_stride, dtype=np.int64)
        if selection.size > self.max_points:
            positions = np.linspace(
                0, selection.size - 1, self.max_points, dtype=np.int64)
            selection = selection[positions]
        selected_xyz = xyz[selection]
        pixels, depths, source_indices = project_points(
            selected_xyz,
            self.rotation,
            self.translation,
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            self.width,
            self.height,
            self.min_depth_m,
            self.max_depth_m,
        )
        # Keep the original LiDAR origin and exactly the points surviving
        # finite/depth/FOV filtering; translation must not affect the colors.
        ranges_m = np.linalg.norm(selected_xyz[source_indices], axis=1)
        # Adjust only the copied camera background. Projected points and the
        # mandatory warning watermark keep their defined display colors.
        scale_image_brightness(image, self.display_gain)
        painted = paint_depth_points(
            image,
            pixels,
            depths,
            ranges_m,
            self.point_radius_px,
            self.color_min_range_m,
            self.color_max_range_m,
            self.color_range_step_m,
            encoding,
            self.color_scheme,
        )
        add_range_legend(image, encoding, self.color_min_range_m,
                         self.color_max_range_m, self.color_range_step_m,
                         self.color_scheme)
        add_preview_watermark(
            image,
            encoding,
            delta_ns / 1.0e6,
            painted,
            point_span_ms,
            self.watermark_scale,
            invalid_diagnostic=self.invalid_diagnostic,
        )

        output = Image()
        output.header.stamp.sec = int(image_message.header.stamp.sec)
        output.header.stamp.nanosec = int(image_message.header.stamp.nanosec)
        output.header.frame_id = str(image_message.header.frame_id)
        output.height = int(image_message.height)
        output.width = int(image_message.width)
        output.encoding = str(image_message.encoding)
        output.is_bigendian = int(image_message.is_bigendian)
        output.step = int(image_message.step)
        # Typed arrays use the ROS message fast path, avoiding Python checks
        # of each of the ~6 million bytes. The array owns a copy of storage.
        output.data = array("B", storage.tobytes())
        self._publisher.publish(output)
        self._published += 1
        if self._published == 1 or self._published % 20 == 0:
            self.get_logger().info(
                "published nominal overlay %d: painted=%d, "
                "scan_start-camera_dt=%.3f ms, point_span=%s ms"
                % (self._published, painted, delta_ns / 1.0e6,
                   "unknown" if point_span_ms is None
                   else "%.3f" % point_span_ms))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = NominalOverlayNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
