from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest

import numpy as np


PACKAGE_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from autohar_lidar_camera_preview.projection import (  # noqa: E402
    add_preview_watermark,
    add_range_legend,
    range_color_table,
    choose_ready_cloud,
    decode_point_cloud,
    image_array_copy,
    next_image_deadline,
    nearest_per_pixel,
    paint_depth_points,
    project_points,
    range_color_bins,
    scale_image_brightness,
    validate_nominal_geometry,
)


R_CAMERA_LIDAR = [
    0.0, -1.0, 0.0,
    0.0, 0.0, -1.0,
    1.0, 0.0, 0.0,
]
CAMERA_CENTER = [0.0, 0.0, -0.125]
T_CAMERA_LIDAR = [0.0, -0.125, 0.0]


class ProjectionTest(unittest.TestCase):

    def _paint_range_row(
        self, ranges, encoding="rgb8", near=1.0, far=70.0, step=0.2,
    ):
        ranges = np.asarray(ranges, dtype=np.float64)
        channels = 4 if encoding in ("rgba8", "bgra8") else 3
        image = np.zeros((1, len(ranges), channels), dtype=np.uint8)
        if channels == 4:
            image[:, :, 3] = 77
        painted = paint_depth_points(
            image,
            np.column_stack((np.arange(len(ranges)),
                             np.zeros(len(ranges)))).astype(np.int32),
            np.full(len(ranges), 10.0),
            ranges,
            radius_px=0, min_range_m=near, max_range_m=far,
            range_step_m=step, encoding=encoding)
        self.assertEqual(painted, len(ranges))
        return image

    def test_nominal_transform_signs_and_projection(self):
        rotation, center, translation = validate_nominal_geometry(
            R_CAMERA_LIDAR, CAMERA_CENTER, T_CAMERA_LIDAR)
        np.testing.assert_allclose(center, [0.0, 0.0, -0.125])
        points = np.asarray([
            [7.6, 0.0, 0.0],   # forward, on the LiDAR axis
            [10.0, 1.0, 0.0],  # LiDAR left -> image left
            [10.0, 0.0, 1.0],  # LiDAR up -> image up
            [-1.0, 0.0, 0.0],  # behind camera
        ])
        pixels, depths, source = project_points(
            points, rotation, translation,
            2318.840579710145, 2318.840579710145,
            811.5, 619.5, 1624, 1240, 0.5, 100.0)
        self.assertEqual(source.tolist(), [0, 1, 2])
        np.testing.assert_allclose(depths, [7.6, 10.0, 10.0])
        self.assertEqual(pixels[0, 0], 812)
        self.assertLessEqual(abs(int(pixels[0, 1]) - 581), 1)
        self.assertLessEqual(abs((619.5 - pixels[0, 1]) - 38.5), 1.0)
        self.assertLess(pixels[1, 0], pixels[0, 0])
        self.assertLess(pixels[2, 1], pixels[0, 1])

    def test_wrong_translation_sign_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must equal -R"):
            validate_nominal_geometry(
                R_CAMERA_LIDAR, CAMERA_CENTER, CAMERA_CENTER)

    def test_decode_handles_offsets_and_row_padding(self):
        fields = [
            SimpleNamespace(name="x", offset=0, datatype=7, count=1),
            SimpleNamespace(name="y", offset=4, datatype=7, count=1),
            SimpleNamespace(name="z", offset=8, datatype=7, count=1),
            SimpleNamespace(name="timestamp", offset=16, datatype=8, count=1),
        ]
        point_step, width, height, row_step = 24, 2, 2, 56
        data = bytearray(row_step * height)
        expected_xyz, expected_timestamps = [], []
        for row in range(height):
            for column in range(width):
                index = row * width + column
                offset = row * row_step + column * point_step
                xyz = (float(index + 1), float(index + 2), float(index + 3))
                timestamp = 1_777_000_000.0 + index * 0.002
                struct.pack_into("<fff", data, offset, *xyz)
                struct.pack_into("<d", data, offset + 16, timestamp)
                expected_xyz.append(xyz)
                expected_timestamps.append(timestamp)
        xyz, timestamps = decode_point_cloud(
            data, fields, point_step, row_step, width, height, False)
        np.testing.assert_allclose(xyz, expected_xyz)
        np.testing.assert_allclose(timestamps, expected_timestamps)

    def test_decode_rejects_missing_xyz_and_short_rows(self):
        fields = [SimpleNamespace(
            name="x", offset=0, datatype=7, count=1)]
        with self.assertRaisesRegex(ValueError, "x/y/z"):
            decode_point_cloud(bytes(16), fields, 16, 16, 1, 1, False)
        xyz_fields = [
            SimpleNamespace(name=name, offset=offset, datatype=7, count=1)
            for name, offset in (("x", 0), ("y", 4), ("z", 8))
        ]
        with self.assertRaisesRegex(ValueError, "row_step"):
            decode_point_cloud(bytes(24), xyz_fields, 12, 12, 2, 1, False)

    def test_pairing_waits_then_selects_nearest_or_drops(self):
        self.assertEqual(choose_ready_cloud(100, [90], 20).state, "wait")
        decision = choose_ready_cloud(100, [90, 104], 20)
        self.assertEqual(
            (decision.state, decision.cloud_index, decision.delta_ns),
            ("pair", 1, 4))
        dropped = choose_ready_cloud(100, [20, 180], 50)
        self.assertEqual(dropped.state, "drop")
        self.assertEqual(abs(dropped.delta_ns), 80)

    def test_center_pixel_z_buffer_keeps_nearest_point(self):
        pixels = np.asarray([[4, 3], [4, 3], [5, 3]], dtype=np.int32)
        depths = np.asarray([5.0, 2.0, 3.0])
        selected = nearest_per_pixel(pixels, depths, width=10)
        self.assertEqual(selected.tolist(), [1, 2])

    def test_image_copy_paint_and_visible_watermark(self):
        source = bytes([0] * (40 * 30 * 3))
        storage, image = image_array_copy(source, 30, 40, 120, "rgb8")
        painted = paint_depth_points(
            image, np.asarray([[20, 20]], dtype=np.int32), np.asarray([5.0]),
            np.asarray([5.2]), radius_px=1,
            min_range_m=1.0, max_range_m=70.0, range_step_m=0.2,
            encoding="rgb8")
        add_preview_watermark(
            image, "rgb8", 4.0, painted, 99.8, scale=1)
        self.assertEqual(painted, 1)
        self.assertEqual(source, bytes([0] * len(source)))
        self.assertGreater(np.count_nonzero(storage), 0)
        self.assertTrue(np.all(image[0, :, 0] == 255))

    def test_range_color_scale_uses_full_gradient_and_clamps(self):
        image = self._paint_range_row(
            [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 100.0],
            near=1.0, far=1.8, step=0.2)
        np.testing.assert_array_equal(image[0], np.asarray([
            [255, 0, 0],
            [255, 255, 0],
            [0, 255, 0],
            [0, 255, 255],
            [0, 0, 255],
            [0, 0, 255],
            [0, 0, 255],
        ], dtype=np.uint8))

    def test_range_bin_boundaries_and_far_clamp(self):
        ranges = [
            0.0, 0.9, 1.0, 1.199999, 1.2, 1.200001,
            1.399999, 1.4, 1.599999, 1.6,
            69.799999, 69.8, 69.999999, 70.0, 70.2, 100.0, 1000.0,
        ]
        np.testing.assert_array_equal(
            range_color_bins(ranges),
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 3,
             343, 344, 344, 345, 345, 345, 345])

    def test_every_decimal_edge_and_its_immediate_float_neighbors(self):
        # Independent decimal literals, not the production floor formula.
        edges = np.asarray([
            float("%.1f" % (1.0 + index / 5.0))
            for index in range(1, 346)
        ])
        expected = np.arange(1, 346)
        np.testing.assert_array_equal(range_color_bins(edges), expected)
        np.testing.assert_array_equal(
            range_color_bins(np.nextafter(edges, -np.inf)), expected - 1)
        np.testing.assert_array_equal(
            range_color_bins(np.nextafter(edges, np.inf)), expected)

    def test_default_scale_has_346_distinct_frame_independent_colors(self):
        ranges = np.r_[1.1 + 0.2 * np.arange(345), 70.0]
        image = self._paint_range_row(ranges)
        self.assertEqual(len(np.unique(image[0], axis=0)), 346)
        self.assertTrue(np.all(np.any(
            image[0, 1:] != image[0, :-1], axis=1)))
        np.testing.assert_array_equal(image[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(image[0, -1], [0, 0, 255])
        distant = self._paint_range_row([70.0, 70.001, 100.0, 1000.0])
        np.testing.assert_array_equal(
            distant[0], np.tile([0, 0, 255], (4, 1)))
        first = self._paint_range_row([1.0, 20.35])
        second = self._paint_range_row([20.35, 100.0])
        np.testing.assert_array_equal(first[0, 1], second[0, 0])

    def test_range_scale_rejects_invalid_limits_and_nonfinite_ranges(self):
        for near, far, step in (
            (1.0, 70.0, 0.0), (1.0, 70.0, -0.2),
            (70.0, 1.0, 0.2), (1.0, 1.0, 0.2),
            (1.0, 70.0, 0.4), (1.0, 70.0, 0.01),
            (np.nan, 70.0, 0.2), (1.0, np.inf, 0.2),
            (1.0, 70.0, np.nan),
        ):
            with self.subTest(near=near, far=far, step=step):
                with self.assertRaisesRegex(ValueError, "range color"):
                    range_color_bins([], near, far, step)
        for ranges in ([np.nan], [np.inf], [[1.0]]):
            with self.assertRaisesRegex(ValueError, "ranges_m"):
                range_color_bins(ranges)
        self.assertEqual(range_color_bins([]).size, 0)

    def test_camera_depth_not_lidar_range_controls_center_occlusion(self):
        image = np.zeros((5, 5, 3), dtype=np.uint8)
        paint_depth_points(
            image, np.asarray([[2, 2], [2, 2]]),
            np.asarray([8.0, 2.0]), np.asarray([1.0, 70.0]),
            radius_px=0, min_range_m=1.0, max_range_m=70.0,
            range_step_m=0.2, encoding="rgb8")
        # The nearer camera Z wins even though its LiDAR range is larger.
        np.testing.assert_array_equal(image[2, 2], [0, 0, 255])

    def test_expanded_points_keep_nearer_camera_depth_across_offsets(self):
        pixels = np.asarray([[2, 2], [1, 2]])
        depths = np.asarray([2.0, 8.0])
        ranges = np.asarray([70.0, 1.0])
        results = []
        for order in (np.asarray([0, 1]), np.asarray([1, 0])):
            image = np.zeros((5, 5, 3), dtype=np.uint8)
            paint_depth_points(
                image, pixels[order], depths[order], ranges[order],
                radius_px=1, min_range_m=1.0, max_range_m=70.0,
                range_step_m=0.2, encoding="rgb8")
            np.testing.assert_array_equal(
                image[1:4, 1:4], np.tile([0, 0, 255], (3, 3, 1)))
            np.testing.assert_array_equal(image[2, 0], [255, 0, 0])
            results.append(image)
        np.testing.assert_array_equal(*results)

    def test_projected_range_uses_original_lidar_and_filtered_sample_indices(self):
        rotation, _, translation = validate_nominal_geometry(
            R_CAMERA_LIDAR, CAMERA_CENTER, T_CAMERA_LIDAR)
        xyz = np.asarray([
            [np.nan, 0.0, 0.0], [500.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0], [500.0, 0.0, 0.0],
            [5.0, 100.0, 0.0], [500.0, 0.0, 0.0],
            [10.0, 4.0, 0.0], [500.0, 0.0, 0.0],
            [75.0, 0.0, 0.0],
        ])
        original = xyz.copy()
        selected_xyz = xyz[np.arange(0, len(xyz), 2)]
        pixels, depths, source_indices = project_points(
            selected_xyz, rotation, translation,
            10.0, 10.0, 15.0, 15.0, 31, 31, 0.5, 100.0)
        np.testing.assert_array_equal(source_indices, [3, 4])
        ranges = np.linalg.norm(selected_xyz[source_indices], axis=1)
        np.testing.assert_allclose(ranges, [np.sqrt(116.0), 75.0])
        np.testing.assert_array_equal(range_color_bins(ranges), [48, 345])
        np.testing.assert_array_equal(depths, [10.0, 75.0])
        image = np.zeros((31, 31, 3), dtype=np.uint8)
        paint_depth_points(
            image, pixels, depths, ranges, radius_px=0,
            min_range_m=1.0, max_range_m=70.0, range_step_m=0.2,
            encoding="rgb8")
        expected = self._paint_range_row(ranges)[0]
        np.testing.assert_array_equal(
            image[pixels[:, 1], pixels[:, 0]], expected)
        np.testing.assert_equal(xyz, original)

    def test_display_gain_darkens_clips_and_preserves_alpha(self):
        image = np.asarray([[[10, 101, 200, 77]]], dtype=np.uint8)
        scale_image_brightness(image, 0.5)
        np.testing.assert_array_equal(image, [[[5, 50, 100, 77]]])
        scale_image_brightness(image, 4.0)
        np.testing.assert_array_equal(image, [[[20, 200, 255, 77]]])
        with self.assertRaisesRegex(ValueError, "display gain"):
            scale_image_brightness(image, 0.0)

    def test_invalid_diagnostic_watermark_is_visibly_distinct(self):
        normal = np.zeros((100, 240, 3), dtype=np.uint8)
        invalid = np.zeros_like(normal)
        add_preview_watermark(
            normal, "rgb8", 4.0, 12, 99.8, scale=1)
        add_preview_watermark(
            invalid, "rgb8", 4.0, 12, 99.8, scale=1,
            invalid_diagnostic=True)
        self.assertFalse(np.array_equal(normal, invalid))
        self.assertGreater(np.count_nonzero(invalid[:20]), 0)
        self.assertTrue(np.all(invalid[0, :, 0] == 255))

    def test_colors_are_constant_within_bin_and_respect_channel_order(self):
        ranges = [1.2, 1.21, 1.399999, 1.4]
        rgb = self._paint_range_row(ranges, "rgb8")
        bgr = self._paint_range_row(ranges, "bgr8")
        np.testing.assert_array_equal(rgb[0, 0], rgb[0, 1])
        np.testing.assert_array_equal(rgb[0, 0], rgb[0, 2])
        self.assertFalse(np.array_equal(rgb[0, 2], rgb[0, 3]))
        np.testing.assert_array_equal(bgr, rgb[:, :, ::-1])
        rgba = self._paint_range_row(ranges, "rgba8")
        bgra = self._paint_range_row(ranges, "bgra8")
        np.testing.assert_array_equal(rgba[:, :, :3], rgb)
        np.testing.assert_array_equal(bgra[:, :, :3], bgr)
        self.assertTrue(np.all(rgba[:, :, 3] == 77))
        self.assertTrue(np.all(bgra[:, :, 3] == 77))

    def test_display_gain_and_invalid_watermark_do_not_change_point_colors(self):
        expected = self._paint_range_row([20.35])[0, 0]
        for gain in (0.1, 1.0, 4.0):
            for invalid in (False, True):
                image = np.full((100, 240, 4), 128, dtype=np.uint8)
                image[:, :, 3] = 77
                scale_image_brightness(image, gain)
                paint_depth_points(
                    image, np.asarray([[100, 90]]), np.asarray([5.0]),
                    np.asarray([20.35]), radius_px=1,
                    min_range_m=1.0, max_range_m=70.0, range_step_m=0.2,
                    encoding="rgba8")
                add_preview_watermark(
                    image, "rgba8", 4.0, 1, 99.8, scale=1,
                    invalid_diagnostic=invalid)
                np.testing.assert_array_equal(image[90, 100, :3], expected)
                np.testing.assert_array_equal(
                    image[80, 20, :3],
                    [min(255, round(128 * gain))] * 3)
                self.assertTrue(np.all(image[:, :, 3] == 77))

    def test_unsupported_image_encoding_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            image_array_copy(bytes(10), 1, 10, 10, "mono8")


if __name__ == "__main__":
    unittest.main()


def test_contrast_bands_keep_distinct_fine_bins_and_separate_neighbors():
    table = range_color_table(1.0, 15.0, .02, "contrast_bands")
    assert table.shape == (701, 3)
    assert len(np.unique(table, axis=0)) == 701
    # The boundary between consecutive meter bands must be conspicuous.
    boundaries = np.arange(50, 701, 50)
    jump = np.linalg.norm(table[boundaries].astype(float) - table[boundaries - 1], axis=1)
    assert np.all(jump > 150)
    bins = range_color_bins([6., 6.019999, 6.02, 7., 100.], 1., 15., .02)
    np.testing.assert_array_equal(bins, [250, 250, 251, 300, 700])
    assert np.array_equal(table[bins[0]], table[bins[1]])
    assert not np.array_equal(table[bins[0]], table[bins[2]])


def test_contrast_paint_keeps_channel_order_occlusion_and_frame_independence():
    for scheme in ("contrast_bands", "gradient_enhanced"):
        pixels = np.array([[0, 0], [1, 0], [1, 0]])
        depth = np.array([3., 2., 8.])
        ranges = np.array([6.01, 7.01, 12.01])
        rgb = np.zeros((1, 2, 3), dtype=np.uint8)
        bgr = rgb.copy()
        for image, encoding in [(rgb, "rgb8"), (bgr, "bgr8")]:
            paint_depth_points(image, pixels, depth, ranges, 0, 1., 15., .02,
                               encoding, scheme)
        np.testing.assert_array_equal(rgb, bgr[:, :, ::-1])
        table = range_color_table(1., 15., .02, scheme)
        np.testing.assert_array_equal(rgb[0], table[range_color_bins([6.01, 7.01], 1., 15., .02)])
        singleton = np.zeros((1, 1, 3), dtype=np.uint8)
        paint_depth_points(singleton, np.array([[0, 0]]), np.array([99.]),
                           np.array([7.01]), 0, 1., 15., .02, "rgb8", scheme)
        np.testing.assert_array_equal(singleton[0, 0], rgb[0, 1])


def test_legend_matches_palette_and_preserves_alpha():
    for scheme in ("contrast_bands", "gradient_enhanced"):
        image = np.full((180, 500, 4), 77, dtype=np.uint8)
        add_range_legend(image, "rgba8", 1., 15., .02, scheme)
        assert np.all(image[:, :, 3] == 77)
        table = range_color_table(1., 15., .02, scheme)
        np.testing.assert_array_equal(image[138, 32, :3], table[0])
        np.testing.assert_array_equal(image[138, 467, :3], table[-1])


def test_contrast_scheme_rejects_unsupported_values():
    for scheme, step in [("unknown", .02), ("contrast_bands", .3)]:
        with np.testing.assert_raises(ValueError):
            range_color_table(1., 7., step, scheme)


def test_image_rate_limit_accepts_10hz_headers_with_small_jitter():
    stamps = 1_000_000_000 + np.arange(100) * 100_000_000
    stamps += np.resize([0, -100_000, 100_000], len(stamps))
    for period, expected in [(100_000_000, 100), (500_000_000, 20)]:
        deadline = -1
        accepted = []
        for index, stamp in enumerate(stamps):
            next_deadline = next_image_deadline(int(stamp), deadline, period)
            if next_deadline is not None:
                accepted.append(index)
                deadline = next_deadline
        assert len(accepted) == expected


def test_image_rate_limit_recovers_from_gap_without_burst():
    deadline = next_image_deadline(1_000_000_000, -1, 100_000_000)
    assert next_image_deadline(1_050_000_000, deadline, 100_000_000) is None
    deadline = next_image_deadline(2_250_000_000, deadline, 100_000_000)
    assert deadline == 2_300_000_000
    assert next_image_deadline(2_260_000_000, deadline, 100_000_000) is None


def test_enhanced_gradient_keeps_fine_bins_without_meter_jumps():
    table = range_color_table(1., 15., .02, "gradient_enhanced")
    original = range_color_table(1., 15., .02, "gradient")
    assert table.shape == (701, 3)
    assert len(np.unique(table, axis=0)) == 701
    changes = np.abs(np.diff(table.astype(int), axis=0))
    assert np.max(changes) <= 2
    assert np.all(np.sum(changes, axis=1) <= 2)
    old_travel = np.abs(np.diff(original.astype(int), axis=0)).sum()
    assert changes.sum() == old_travel * 1.25
    np.testing.assert_array_equal(table[[0, -1]], [[255, 0, 0], [255, 0, 255]])
