"""Image layout and coordinate handling, independent of ROS and torch."""
from dataclasses import dataclass
import numpy as np
from PIL import Image

UNKNOWN_ID = 65535
RESAMPLING = getattr(Image, "Resampling", Image)


def decode_rgb(message):
    if message.encoding not in ("rgb8", "bgr8", "bayer_gbrg8"):
        raise ValueError("expected rgb8, bgr8 or CT020 bayer_gbrg8")
    h, w, step = int(message.height), int(message.width), int(message.step)
    bayer = message.encoding == "bayer_gbrg8"
    channels = 1 if bayer else 3
    if h <= 0 or w <= 0 or step < w * channels:
        raise ValueError("invalid image dimensions or row stride")
    buf = np.frombuffer(message.data, dtype=np.uint8)
    if buf.size != h * step:
        raise ValueError("image data size does not match height * step")
    if bayer:
        if min(h, w) < 4 or h % 2 or w % 2:
            raise ValueError("Bayer GBRG requires even dimensions of at least 4 pixels")
        import cv2
        mosaic = np.ascontiguousarray(buf.reshape(h, step)[:, :w])
        # ROS cv_bridge maps physical GBRG to OpenCV's historical GR alias.
        return cv2.cvtColor(mosaic, cv2.COLOR_BayerGR2RGB)
    rgb = buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
    if message.encoding == "bgr8":
        rgb = rgb[:, :, ::-1]
    return np.ascontiguousarray(rgb)


@dataclass(frozen=True)
class ImageGeometry:
    original_h: int
    original_w: int
    resized_h: int
    resized_w: int
    top: int
    left: int


def letterbox(rgb, height, width, fill=(124, 116, 104)):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected HxWx3 uint8 RGB image")
    h, w = rgb.shape[:2]
    if min(h, w, height, width) <= 0:
        raise ValueError("image dimensions must be positive")
    scale = min(height / h, width / w)
    rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (height - rh) // 2, (width - rw) // 2
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = fill
    canvas[top:top + rh, left:left + rw] = np.asarray(
        Image.fromarray(rgb).resize((rw, rh), RESAMPLING.BILINEAR))
    return canvas, ImageGeometry(h, w, rh, rw, top, left)


def restore_maps(labels, confidence, geometry, threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    g = geometry
    if labels.shape != confidence.shape or labels.ndim != 2:
        raise ValueError("label/confidence shapes must match")
    if (g.top < 0 or g.left < 0 or g.top + g.resized_h > labels.shape[0]
            or g.left + g.resized_w > labels.shape[1]):
        raise ValueError("invalid letterbox crop")
    crop = np.s_[g.top:g.top + g.resized_h, g.left:g.left + g.resized_w]
    size = (g.original_w, g.original_h)
    # Both maps use the same nearest-neighbour pixel mapping. Scores therefore
    # belong to the returned class, rather than a mixture across class borders.
    ids = np.array(Image.fromarray(labels[crop].astype(np.uint16)).resize(
        size, RESAMPLING.NEAREST), dtype=np.uint16)
    scores = np.array(Image.fromarray(confidence[crop].astype(np.float32)).resize(
        size, RESAMPLING.NEAREST), dtype=np.float32)
    invalid = ~np.isfinite(scores)
    ids[invalid | (scores < threshold)] = UNKNOWN_ID
    scores[invalid] = 0.0
    return ids, scores


def palette(count):
    if not 0 < count < UNKNOWN_ID:
        raise ValueError("class count must fit uint16 with reserved unknown ID")
    colors = np.zeros((count, 3), dtype=np.uint8)
    for i in range(count):
        value = i + 1
        for bit in range(8):
            colors[i, 0] |= ((value >> 0) & 1) << (7 - bit)
            colors[i, 1] |= ((value >> 1) & 1) << (7 - bit)
            colors[i, 2] |= ((value >> 2) & 1) << (7 - bit)
            value >>= 3
    return colors


def render(rgb, labels, colors, alpha):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("overlay_alpha must be in [0, 1]")
    valid = labels != UNKNOWN_ID
    if np.any(labels[valid] >= len(colors)):
        raise ValueError("label outside model class table")
    colored = np.zeros_like(rgb)
    colored[valid] = colors[labels[valid]]
    overlay = rgb.copy()
    overlay[valid] = np.rint(
        rgb[valid] * (1 - alpha) + colored[valid] * alpha).astype(np.uint8)
    return colored, overlay


def restore_probabilities(probabilities, geometry):
    """Restore all softmax channels with the existing nearest pixel mapping.

    This optional output is for offline continuity experiments. It does not
    change the default label/maximum-confidence restoration or ROS messages.
    """
    p = np.asarray(probabilities, dtype=np.float32)
    g = geometry
    if p.ndim != 3 or p.shape[-1] < 1 or not np.isfinite(p).all():
        raise ValueError("expected finite H x W x C probabilities")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(-1), 1, atol=2e-4, rtol=0):
        raise ValueError("probabilities must be normalized")
    if (g.top < 0 or g.left < 0 or g.resized_h <= 0 or g.resized_w <= 0 or
            g.original_h <= 0 or g.original_w <= 0 or
            g.top + g.resized_h > p.shape[0] or g.left + g.resized_w > p.shape[1]):
        raise ValueError("invalid letterbox crop")
    crop = p[g.top:g.top+g.resized_h, g.left:g.left+g.resized_w]
    # Pillow's float and uint16 nearest paths can disagree at sampling ties.
    # Explicit uint16 coordinate maps preserve the established LABEL mapping.
    if max(g.resized_h, g.resized_w) > 65535:
        raise ValueError("probability grid exceeds coordinate map range")
    yy, xx = np.indices((g.resized_h, g.resized_w), dtype=np.uint16)
    size = (g.original_w, g.original_h)
    yi = np.array(Image.fromarray(yy).resize(size, RESAMPLING.NEAREST))
    xi = np.array(Image.fromarray(xx).resize(size, RESAMPLING.NEAREST))
    return np.ascontiguousarray(crop[yi, xi])
