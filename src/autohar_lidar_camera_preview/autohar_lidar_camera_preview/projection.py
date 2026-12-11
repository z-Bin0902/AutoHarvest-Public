"""Pure NumPy helpers for the uncalibrated nominal projection preview.

Nothing in this module publishes TF or writes calibration state.  The caller
must keep the result visibly marked as a nominal, static-scene-only preview.
"""

from __future__ import annotations

from dataclasses import dataclass
import colorsys
from decimal import Decimal
from functools import lru_cache
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


_POINTFIELD_DTYPES = {
    1: "i1",  # INT8
    2: "u1",  # UINT8
    3: "i2",  # INT16
    4: "u2",  # UINT16
    5: "i4",  # INT32
    6: "u4",  # UINT32
    7: "f4",  # FLOAT32
    8: "f8",  # FLOAT64
}

_IMAGE_CHANNELS = {
    "rgb8": 3,
    "bgr8": 3,
    "rgba8": 4,
    "bgra8": 4,
}


@dataclass(frozen=True)
class PairDecision:
    """Decision for one oldest pending image and a timestamped cloud queue."""

    state: str
    cloud_index: Optional[int] = None
    delta_ns: Optional[int] = None


def choose_ready_cloud(
    image_stamp_ns: int,
    cloud_stamps_ns: Sequence[int],
    max_delta_ns: int,
) -> PairDecision:
    """Choose the nearest cloud once a cloud at/after the image is present.

    Waiting for the stream to cross the image timestamp prevents an early
    callback from pairing the image with an older scan before the nearer next
    scan arrives.  This is association only, not exposure-time estimation.
    """

    if max_delta_ns <= 0:
        raise ValueError("max_delta_ns must be positive")
    if not cloud_stamps_ns or max(cloud_stamps_ns) < image_stamp_ns:
        return PairDecision("wait")
    distances = [abs(int(stamp) - int(image_stamp_ns))
                 for stamp in cloud_stamps_ns]
    index = min(range(len(distances)), key=distances.__getitem__)
    delta_ns = int(cloud_stamps_ns[index]) - int(image_stamp_ns)
    if abs(delta_ns) > max_delta_ns:
        return PairDecision("drop", cloud_index=index, delta_ns=delta_ns)
    return PairDecision("pair", cloud_index=index, delta_ns=delta_ns)


def next_image_deadline(stamp_ns, deadline_ns, period_ns):
    """Phase-preserving image throttle with bounded header timestamp jitter."""
    if period_ns <= 0:
        raise ValueError("image output period must be positive")
    if deadline_ns < 0:
        return stamp_ns + period_ns
    tolerance_ns = min(5_000_000, period_ns // 20)
    if stamp_ns + tolerance_ns < deadline_ns:
        return None
    periods = max(1, (stamp_ns - deadline_ns) // period_ns + 1)
    return deadline_ns + periods * period_ns


def validate_nominal_geometry(
    r_camera_lidar: Iterable[float],
    camera_center_in_lidar_m: Iterable[float],
    t_camera_lidar_m: Iterable[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate R and the sign-sensitive relation ``t = -R * C``."""

    rotation = np.asarray(tuple(r_camera_lidar), dtype=np.float64)
    center = np.asarray(tuple(camera_center_in_lidar_m), dtype=np.float64)
    translation = np.asarray(tuple(t_camera_lidar_m), dtype=np.float64)
    if rotation.size != 9 or center.size != 3 or translation.size != 3:
        raise ValueError("R must contain 9 values and C/t must contain 3")
    rotation = rotation.reshape(3, 3)
    if not (np.all(np.isfinite(rotation)) and np.all(np.isfinite(center))
            and np.all(np.isfinite(translation))):
        raise ValueError("nominal geometry must contain only finite values")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1.0e-9):
        raise ValueError("r_camera_lidar must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-9):
        raise ValueError("r_camera_lidar must be a proper rotation")
    expected_translation = -(rotation @ center)
    if not np.allclose(translation, expected_translation, atol=1.0e-9):
        raise ValueError(
            "t_camera_lidar_m must equal -R * camera_center_in_lidar_m"
        )
    return rotation, center, translation


def _structured_dtype(fields, point_step: int, is_bigendian: bool):
    if point_step <= 0:
        raise ValueError("point_step must be positive")
    endian = ">" if is_bigendian else "<"
    names = []
    formats = []
    offsets = []
    seen = set()
    for field in fields:
        name = str(field.name)
        datatype = int(field.datatype)
        count = int(field.count)
        if count != 1 or datatype not in _POINTFIELD_DTYPES:
            continue
        if name in seen:
            raise ValueError("duplicate PointCloud2 field: %s" % name)
        dtype = np.dtype(endian + _POINTFIELD_DTYPES[datatype])
        offset = int(field.offset)
        if offset < 0 or offset + dtype.itemsize > point_step:
            raise ValueError("PointCloud2 field lies outside point_step: %s" % name)
        names.append(name)
        formats.append(dtype)
        offsets.append(offset)
        seen.add(name)
    if not {"x", "y", "z"}.issubset(seen):
        raise ValueError("PointCloud2 must contain scalar x/y/z fields")
    return np.dtype({
        "names": names,
        "formats": formats,
        "offsets": offsets,
        "itemsize": point_step,
    })


def decode_point_cloud(
    data,
    fields,
    point_step: int,
    row_step: int,
    width: int,
    height: int,
    is_bigendian: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode x/y/z and optional absolute ``timestamp`` from PointCloud2.

    Organized clouds and row padding are handled explicitly.  Unsupported
    vector fields are ignored, while missing scalar x/y/z is rejected.
    """

    width = int(width)
    height = int(height)
    point_step = int(point_step)
    row_step = int(row_step)
    if width < 0 or height < 0:
        raise ValueError("PointCloud2 width/height must be non-negative")
    if width == 0 or height == 0:
        return np.empty((0, 3), dtype=np.float64), None
    if row_step < width * point_step:
        raise ValueError("row_step is smaller than width * point_step")
    dtype = _structured_dtype(fields, point_step, bool(is_bigendian))
    raw = bytes(data)
    required = row_step * height
    if len(raw) < required:
        raise ValueError("PointCloud2 data is shorter than row_step * height")
    if row_step == width * point_step:
        array = np.frombuffer(raw, dtype=dtype, count=width * height)
    else:
        organized = np.ndarray(
            shape=(height, width),
            dtype=dtype,
            buffer=raw,
            strides=(row_step, point_step),
        )
        array = organized.reshape(-1).copy()
    xyz = np.column_stack((array["x"], array["y"], array["z"]))
    xyz = np.asarray(xyz, dtype=np.float64)
    timestamps = None
    if "timestamp" in (array.dtype.names or ()):
        timestamps = np.asarray(array["timestamp"], dtype=np.float64)
    return xyz, timestamps


def project_points(
    points_lidar: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    min_depth_m: float,
    max_depth_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform FLU LiDAR points and apply a zero-distortion pinhole model."""

    points = np.asarray(points_lidar, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_lidar must have shape (N, 3)")
    if not (fx > 0.0 and fy > 0.0 and width > 0 and height > 0):
        raise ValueError("intrinsics and image dimensions must be positive")
    if not (0.0 <= min_depth_m < max_depth_m):
        raise ValueError("camera depth limits are invalid")
    finite_lidar = np.all(np.isfinite(points), axis=1)
    source_indices = np.flatnonzero(finite_lidar)
    if source_indices.size == 0:
        return (np.empty((0, 2), dtype=np.int32),
                np.empty(0, dtype=np.float64), source_indices)
    camera = points[finite_lidar] @ rotation.T + translation
    depth = camera[:, 2]
    valid_depth = (
        np.all(np.isfinite(camera), axis=1)
        & (depth > float(min_depth_m))
        & (depth <= float(max_depth_m))
    )
    camera = camera[valid_depth]
    depth = depth[valid_depth]
    source_indices = source_indices[valid_depth]
    if depth.size == 0:
        return (np.empty((0, 2), dtype=np.int32), depth, source_indices)
    u = float(fx) * camera[:, 0] / depth + float(cx)
    v = float(fy) * camera[:, 1] / depth + float(cy)
    pixels = np.rint(np.column_stack((u, v))).astype(np.int64)
    inside = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < int(width))
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < int(height))
    )
    return (pixels[inside].astype(np.int32), depth[inside],
            source_indices[inside])


def nearest_per_pixel(
    pixels: np.ndarray,
    depths: np.ndarray,
    width: int,
) -> np.ndarray:
    """Return indexes of the nearest projected point at each center pixel."""

    pixels = np.asarray(pixels)
    depths = np.asarray(depths, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) != len(depths):
        raise ValueError("pixels/depths shapes do not match")
    if len(pixels) == 0:
        return np.empty(0, dtype=np.int64)
    linear = pixels[:, 1].astype(np.int64) * int(width) + pixels[:, 0]
    order = np.lexsort((depths, linear))
    ordered_linear = linear[order]
    first = np.r_[True, ordered_linear[1:] != ordered_linear[:-1]]
    return order[first]


def image_array_copy(data, height: int, width: int, step: int, encoding: str):
    """Copy a supported ROS Image into storage and a HxWxC pixel view."""

    if encoding not in _IMAGE_CHANNELS:
        raise ValueError("unsupported image encoding: %s" % encoding)
    channels = _IMAGE_CHANNELS[encoding]
    height = int(height)
    width = int(width)
    step = int(step)
    if height <= 0 or width <= 0 or step < width * channels:
        raise ValueError("invalid image dimensions or step")
    required = height * step
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if raw.size < required:
        raise ValueError("image data is shorter than height * step")
    storage = raw[:required].copy().reshape(height, step)
    image = storage[:, :width * channels].reshape(height, width, channels)
    return storage, image


def scale_image_brightness(image: np.ndarray, gain: float) -> None:
    """Apply a preview-only digital gain to RGB/BGR channels in place."""

    gain = float(gain)
    if not np.isfinite(gain) or not 0.05 <= gain <= 4.0:
        raise ValueError("display gain must be in [0.05, 4.0]")
    if (image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] not in (3, 4)):
        raise ValueError("image must be uint8 RGB/BGR with 3 or 4 channels")
    if gain == 1.0:
        return
    color = image[:, :, :3]
    scaled = np.rint(color.astype(np.float32) * gain)
    np.clip(scaled, 0.0, 255.0, out=scaled)
    color[:] = scaled.astype(np.uint8)


@lru_cache(maxsize=16)
def _range_color_scale(near: float, far: float, step: float):
    """Build fixed decimal bin edges and an RGB lookup table once per scale."""

    if not (np.all(np.isfinite([near, far, step]))
            and 0.0 <= near < far and step > 0.0):
        raise ValueError("range color limits and step must be finite and positive")
    near_decimal, far_decimal, step_decimal = map(
        lambda value: Decimal(str(value)), (near, far, step))
    intervals = (far_decimal - near_decimal) / step_decimal
    # This four-leg 8-bit ramp has 1021 distinct colors. Reject a scale that
    # cannot give every interval (including the terminal bin) its own color.
    if (intervals != intervals.to_integral_value()
            or not 1 <= intervals <= 1020):
        raise ValueError(
            "range color span must contain 1..1020 whole steps")
    last_bin = int(intervals)
    # Decimal construction avoids floor((1.2 - 1.0) / 0.2) becoming zero.
    # searchsorted also keeps the float immediately below an edge in its
    # previous bin; no broad epsilon shifts real sub-boundary distances.
    edges = np.asarray([
        float(near_decimal + step_decimal * index)
        for index in range(1, last_bin + 1)
    ], dtype=np.float64)
    phase = np.linspace(0.0, 4.0, last_bin + 1)
    red = np.clip(2.0 - phase, 0.0, 1.0)
    green = np.clip(2.0 - np.abs(phase - 2.0), 0.0, 1.0)
    blue = np.clip(phase - 2.0, 0.0, 1.0)
    rgb = np.rint(255.0 * np.column_stack((red, green, blue))).astype(np.uint8)
    return edges, rgb


def range_color_bins(
    ranges_m: np.ndarray,
    near: float = 1.0,
    far: float = 70.0,
    step: float = 0.2,
) -> np.ndarray:
    """Return fixed [near, near+step) bins, clamped below near and at far."""

    edges, _ = _range_color_scale(float(near), float(far), float(step))
    ranges = np.asarray(ranges_m, dtype=np.float64)
    if ranges.ndim != 1 or not np.all(np.isfinite(ranges)):
        raise ValueError("ranges_m must be a finite one-dimensional array")
    return np.searchsorted(edges, ranges, side="right")


@lru_cache(maxsize=16)
def range_color_table(near, far, step, scheme="gradient"):
    """Fixed distance colors, independent of the points in each frame."""
    _, gradient = _range_color_scale(float(near), float(far), float(step))
    if scheme == "gradient":
        return gradient
    if scheme == "gradient_enhanced":
        # Extend the old red-to-blue ramp by one continuous leg to magenta:
        # 25% more color travel, without jumps at meter boundaries.
        hues = np.linspace(0.0, 5.0 / 6.0, len(gradient))
        return np.rint(255 * np.asarray([
            colorsys.hsv_to_rgb(float(h), 1.0, 1.0) for h in hues
        ])).astype(np.uint8)
    if scheme != "contrast_bands":
        raise ValueError(
            "color_scheme must be gradient, gradient_enhanced or contrast_bands")
    bins_per_meter = Decimal("1") / Decimal(str(step))
    if bins_per_meter != bins_per_meter.to_integral_value() or bins_per_meter < 1:
        raise ValueError("contrast_bands requires a step that evenly divides one meter")
    count = int(bins_per_meter)
    indices = np.arange(len(gradient))
    bands = indices // count
    fraction = (indices % count) / max(count - 1, 1)
    # Golden-angle hue spacing separates neighboring distance bands. Within
    # each band, brightness retains the fine distance bins without rescaling
    # to the points in a particular frame.
    hues = np.mod(bands * 0.3819660112501051, 1.0)
    values = .6 + .4 * fraction
    rgb = np.rint(255 * np.asarray([
        colorsys.hsv_to_rgb(float(h), .95, float(v))
        for h, v in zip(hues, values)
    ])).astype(np.uint8)
    if len(np.unique(rgb, axis=0)) != len(rgb):
        raise ValueError("contrast_bands step is too fine for distinct 8-bit colors")
    return rgb


def _range_colors(ranges_m, near, far, step, encoding, scheme="gradient"):
    bins = range_color_bins(ranges_m, near, far, step)
    table = range_color_table(float(near), float(far), float(step), scheme)
    rgb = table[bins]
    if encoding in ("bgr8", "bgra8"):
        rgb = rgb[:, ::-1]
    return rgb


def paint_depth_points(
    image: np.ndarray,
    pixels: np.ndarray,
    depths: np.ndarray,
    ranges_m: np.ndarray,
    radius_px: int,
    min_range_m: float,
    max_range_m: float,
    range_step_m: float,
    encoding: str,
    color_scheme: str = "gradient",
) -> int:
    """Color by LiDAR range while resolving all occlusion by camera depth."""

    if encoding not in _IMAGE_CHANNELS:
        raise ValueError("unsupported image encoding: %s" % encoding)
    radius_px = int(radius_px)
    if radius_px < 0 or radius_px > 8:
        raise ValueError("radius_px must be in [0, 8]")
    ranges = np.asarray(ranges_m, dtype=np.float64)
    if ranges.ndim != 1 or len(ranges) != len(depths):
        raise ValueError("ranges_m/depths shapes do not match")
    selected = nearest_per_pixel(pixels, depths, image.shape[1])
    if selected.size == 0:
        return 0
    centers = np.asarray(pixels, dtype=np.int32)[selected]
    selected_depths = np.asarray(depths, dtype=np.float64)[selected]
    colors = _range_colors(
        ranges[selected], min_range_m, max_range_m, range_step_m, encoding, color_scheme)
    # Draw far-to-near so a near point wins where expanded squares overlap.
    order = np.argsort(selected_depths)[::-1]
    centers = centers[order]
    selected_depths = selected_depths[order]
    colors = colors[order]
    height, width = image.shape[:2]
    z_buffer = np.full((height, width), np.inf, dtype=np.float64)
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            u = centers[:, 0] + dx
            v = centers[:, 1] + dy
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            u, v = u[inside], v[inside]
            candidate_depths = selected_depths[inside]
            # A later square offset must not overwrite a nearer point drawn
            # during an earlier offset. Centers are unique for each offset.
            visible = candidate_depths < z_buffer[v, u]
            z_buffer[v[visible], u[visible]] = candidate_depths[visible]
            image[v[visible], u[visible], :3] = colors[inside][visible]
    return int(selected.size)


_FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 6, 6),
    "?": (14, 17, 1, 2, 4, 0, 4),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 1, 14),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "Y": (17, 17, 10, 4, 4, 4, 4),
}


def _encoded_rgb(rgb, encoding: str):
    color = np.asarray(rgb, dtype=np.uint8)
    if encoding in ("bgr8", "bgra8"):
        color = color[::-1]
    return color


def _draw_text(image, x: int, y: int, text: str, rgb, scale: int, encoding: str):
    color = _encoded_rgb(rgb, encoding)
    cursor = int(x)
    for character in text.upper():
        rows = _FONT.get(character, _FONT["?"])
        for row_index, bits in enumerate(rows):
            for column in range(5):
                if bits & (1 << (4 - column)):
                    x0 = cursor + column * scale
                    y0 = y + row_index * scale
                    image[y0:y0 + scale, x0:x0 + scale, :3] = color
        cursor += 6 * scale


def add_preview_watermark(
    image: np.ndarray,
    encoding: str,
    delta_ms: float,
    point_count: int,
    point_span_ms: Optional[float],
    scale: int = 2,
    invalid_diagnostic: bool = False,
) -> None:
    """Add an in-pixel warning banner and border that cannot be mistaken."""

    if encoding not in _IMAGE_CHANNELS:
        raise ValueError("unsupported image encoding: %s" % encoding)
    scale = int(scale)
    if scale < 1 or scale > 4:
        raise ValueError("watermark scale must be in [1, 4]")
    line_height = 7 * scale + 3
    timing_line = "STATIC ONLY  DT {:+06.1f} MS".format(float(delta_ms))
    if point_span_ms is None:
        points_line = "POINTS {}  SPAN UNKNOWN".format(int(point_count))
    else:
        points_line = "POINTS {}  SPAN {:05.1f} MS".format(
            int(point_count), float(point_span_ms))
    if invalid_diagnostic:
        lines = (
            ("INVALID SESSION INPUT", (255, 32, 32)),
            ("DIAGNOSTIC ONLY", (255, 255, 255)),
            ("NOMINAL UNCALIBRATED", (255, 64, 64)),
            (timing_line, (255, 200, 32)),
            (points_line, (255, 255, 255)),
        )
    else:
        lines = (
            ("NOMINAL UNCALIBRATED", (255, 64, 64)),
            (timing_line, (255, 200, 32)),
            (points_line, (255, 255, 255)),
        )
    banner_height = min(image.shape[0], len(lines) * line_height + 4)
    image[:banner_height, :, :3] //= 4
    for index, (text, color) in enumerate(lines):
        _draw_text(
            image, 8, 3 + index * line_height, text,
            color, scale, encoding)
    border = min(3, image.shape[0] // 2, image.shape[1] // 2)
    if border > 0:
        color = _encoded_rgb((255, 32, 32), encoding)
        image[:border, :, :3] = color
        image[-border:, :, :3] = color
        image[:, :border, :3] = color
        image[:, -border:, :3] = color


def add_range_legend(image, encoding, near, far, step, scheme):
    """Draw the exact fixed palette and meter ticks inside the copied image."""
    height, width = image.shape[:2]
    if width < 400 or height < 160:
        return
    x0, x1 = 32, width - 32
    y0 = height - 66
    image[y0:height - 4, 4:width - 4, :3] = 20
    title = ("BANDS 1.0  STEP " if scheme == "contrast_bands" else "STEP ") + ("%g" % step)
    _draw_text(image, x0, y0 + 5, "DIST M  " + title, (240, 240, 240), 2, encoding)
    ranges = np.linspace(near, far, x1 - x0)
    colors = _range_colors(ranges, near, far, step, encoding, scheme)
    image[y0 + 24:y0 + 40, x0:x1, :3] = colors[None, :, :]
    tick_count = min(15, max(2, (x1 - x0) // 85))
    for value in np.linspace(near, far, tick_count):
        x = int(round(x0 + (x1 - x0 - 1) * (value - near) / (far - near)))
        image[y0 + 40:y0 + 44, x:x + 1, :3] = 230
        text = "%g" % round(float(value), 1)
        label_x = max(4, min(width - 6 * len(text) - 4, x - 3 * len(text)))
        _draw_text(image, label_x, y0 + 48, text, (240, 240, 240), 1, encoding)
