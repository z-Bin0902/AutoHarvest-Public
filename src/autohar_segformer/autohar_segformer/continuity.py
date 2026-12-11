"""CPU prototype for four-class continuity; no training or model inference.

Input: genuine H x W x 4 softmax probabilities, RGB uint8 at the same size.
Class 0 is rice; 1 road; 2 harvested; 3 other; unknown is 65535.
Keep this prototype separate from ROS until actual sequence validation passes.
"""
from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN = 65535


@dataclass(frozen=True)
class Settings:
    threshold: float = 0.5
    protect_confidence: float = 0.9
    spatial_strength: float = 0.35
    color_sigma: float = 0.10
    temporal_strength: float = 0.35
    fb_max_pixels: float = 1.5

    def __post_init__(self):
        values = list(self.__dict__.values())
        if not np.all(np.isfinite(values)):
            raise ValueError('settings must be finite')
        if not 0 < self.threshold <= self.protect_confidence <= 1:
            raise ValueError('invalid confidence settings')
        if not 0 <= self.spatial_strength <= 1 or not 0 <= self.temporal_strength <= 1:
            raise ValueError('invalid mixing strengths')
        if self.color_sigma <= 0 or self.fb_max_pixels <= 0:
            raise ValueError('invalid color/flow tolerances')


def probabilities(value):
    p = np.asarray(value, dtype=np.float32)
    if p.ndim != 3 or p.shape[-1] != 4 or min(p.shape[:2]) < 2:
        raise ValueError('expected H x W x 4 probabilities, H/W >= 2')
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('probabilities must be finite and in [0, 1]')
    if not np.allclose(p.sum(axis=-1), 1, atol=2e-4, rtol=0):
        raise ValueError('expected normalized probabilities, not logits')
    return p


def rgb_image(value, shape):
    rgb = np.asarray(value)
    if rgb.dtype != np.uint8 or rgb.shape != tuple(shape) + (3,):
        raise ValueError('RGB must be uint8 and share the probability grid')
    return rgb


def labels(p, threshold=0.5):
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be finite and in (0, 1]")
    p = probabilities(p)
    result = p.argmax(axis=-1).astype(np.uint16)
    result[p.max(axis=-1) < threshold] = UNKNOWN
    return result


def spatial(p, rgb, config=Settings()):
    """One edge-weighted four-neighbour step, with weak-pixel updates only.

    This is a local baseline, not whole-field region segmentation. Unknown
    pixels neither vote nor change; high-confidence thin structures are kept.
    """
    p = probabilities(p)
    rgb = rgb_image(rgb, p.shape[:2]).astype(np.float32) / 255.0
    if config.spatial_strength == 0:
        return p.copy()
    confidence = p.max(axis=-1)
    known = confidence >= config.threshold
    numerator, denominator = p.copy(), np.ones(p.shape[:2], np.float32)
    h, w = p.shape[:2]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        dst = (slice(max(0, -dy), min(h, h-dy)),
               slice(max(0, -dx), min(w, w-dx)))
        src = (slice(max(0, dy), min(h, h+dy)),
               slice(max(0, dx), min(w, w+dx)))
        diff = np.mean((rgb[dst] - rgb[src]) ** 2, axis=-1)
        weight = np.exp(-diff / (2 * config.color_sigma ** 2)) * known[src]
        numerator[dst] += weight[..., None] * p[src]
        denominator[dst] += weight
    average = numerator / denominator[..., None]
    mixed = (1-config.spatial_strength) * p + config.spatial_strength * average
    update = known & (confidence < config.protect_confidence)
    out = p.copy()
    out[update] = mixed[update]
    return probabilities(out)


def estimate_flow(current_rgb, previous_rgb):
    """Return current->previous flow and previous->current flow, in pixels."""
    if current_rgb.shape != previous_rgb.shape:
        raise ValueError('sequence size changed; reset history')
    current = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
    previous = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    h, w = current.shape
    scale = min(1.0, 512.0 / max(h, w))
    nh, nw = max(2, round(h*scale)), max(2, round(w*scale))
    if (nh, nw) != (h, w):
        current = cv2.resize(current, (nw, nh), interpolation=cv2.INTER_AREA)
        previous = cv2.resize(previous, (nw, nh), interpolation=cv2.INTER_AREA)
    args = (None, 0.5, 3, 15, 3, 5, 1.2, 0)
    backward = cv2.calcOpticalFlowFarneback(current, previous, *args)
    forward = cv2.calcOpticalFlowFarneback(previous, current, *args)
    if (nh, nw) != (h, w):
        factors = np.array([w/nw, h/nh], np.float32)
        backward = cv2.resize(backward, (w, h), interpolation=cv2.INTER_LINEAR) * factors
        forward = cv2.resize(forward, (w, h), interpolation=cv2.INTER_LINEAR) * factors
    return backward, forward


def alignment(backward, forward, config=Settings()):
    """Image-derived support shared by all methods, independent of labels."""
    b, f = np.asarray(backward, np.float32), np.asarray(forward, np.float32)
    if b.ndim != 3 or b.shape[-1] != 2 or f.shape != b.shape:
        raise ValueError('flow must be H x W x 2, matching in both directions')
    h, w = b.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    finite_b = np.isfinite(b).all(axis=-1)
    safe_b = np.where(finite_b[..., None], b, 0)
    mx, my = x + safe_b[..., 0], y + safe_b[..., 1]
    inside = finite_b & (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
    finite_f = np.isfinite(f).all(axis=-1)
    safe_f = np.where(finite_f[..., None], f, 0)
    warped_f = cv2.remap(safe_f, mx, my, cv2.INTER_LINEAR)
    support = cv2.remap(finite_f.astype(np.float32), mx, my, cv2.INTER_LINEAR)
    residual = np.linalg.norm(safe_b + warped_f, axis=-1)
    valid = inside & (support >= 0.99999) & (residual <= config.fb_max_pixels)
    return mx, my, valid


def warp_history(previous, mapping, config=Settings()):
    p = probabilities(previous)
    mx, my, geometric = mapping
    if p.shape[:2] != mx.shape:
        raise ValueError('history size changed; reset history')
    warped = cv2.remap(p, mx, my, cv2.INTER_LINEAR)
    known = (p.max(axis=-1) >= config.threshold).astype(np.float32)
    support = cv2.remap(known, mx, my, cv2.INTER_LINEAR)
    valid = geometric & (support >= 0.99999) & (warped.max(axis=-1) >= config.threshold)
    # Invalid samples are explicitly excluded, never treated as background.
    return warped, valid


def temporal(current, histories, config=Settings()):
    """Blend directly warped, non-recursive history with current evidence.

    histories contains (warped_probabilities, valid) for at most two prior
    frames: a literal three-frame window. Do not feed fused outputs back in.
    """
    p = probabilities(current)
    if len(histories) > 2:
        raise ValueError('maximum of two historical frames')
    if not histories or config.temporal_strength == 0:
        return p.copy()
    numerator, count = np.zeros_like(p), np.zeros(p.shape[:2], np.float32)
    for warped, valid in histories:
        warped, valid = np.asarray(warped), np.asarray(valid, bool)
        if warped.shape != p.shape or valid.shape != p.shape[:2]:
            raise ValueError('warped history shape mismatch')
        if (not np.isfinite(warped[valid]).all() or
                np.any(warped[valid] < 0) or
                not np.allclose(warped[valid].sum(axis=-1), 1, atol=2e-4, rtol=0)):
            raise ValueError('invalid probability on supported history')
        valid = valid & (warped.max(axis=-1) >= config.threshold)
        numerator += np.where(valid[..., None], warped, 0)
        count += valid
    confidence = p.max(axis=-1)
    update = ((count > 0) & (confidence >= config.threshold) &
              (confidence < config.protect_confidence))
    out = p.copy()
    average = numerator / np.maximum(count, 1)[..., None]
    out[update] = ((1-config.temporal_strength)*p[update] +
                   config.temporal_strength*average[update])
    return probabilities(out)


def pair_metrics(current_labels, previous_labels, mapping):
    """Report label changes on the SAME RGB/flow support for every arm.

    Unknown transitions count as changes. Report known-only rates separately
    with their denominator, so changing coverage cannot hide disagreement.
    """
    mx, my, support = mapping
    previous = cv2.remap(previous_labels.astype(np.float32), mx, my,
                         cv2.INTER_NEAREST, borderValue=UNKNOWN).astype(np.uint16)
    current = np.asarray(current_labels)
    count = int(support.sum())
    both_known = support & (current < 4) & (previous < 4)
    known_count = int(both_known.sum())
    return {
        'flow_support_pixels': count,
        'flow_support_fraction': float(support.mean()),
        'changed_pixels_including_unknown': int(((current != previous) & support).sum()),
        'change_fraction_including_unknown': float(np.mean(current[support] != previous[support])) if count else None,
        'both_known_pixels': known_count,
        'known_class_change_fraction': float(np.mean(current[both_known] != previous[both_known])) if known_count else None,
        'current_unknown_fraction_on_support': float(np.mean(current[support] == UNKNOWN)) if count else None,
    }
