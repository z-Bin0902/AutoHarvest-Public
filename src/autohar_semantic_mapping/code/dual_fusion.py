"""Same-frame four-class refinement; no image-to-image temporal propagation."""
import hashlib
import json
import math
from collections import Counter, OrderedDict
import cv2
import numpy as np

POLICY = 'same_frame_confidence_v1'


def settings(cfg):
    p = dict(enabled=False, rate_hz=1., unet_weight=.8, confidence_min=.75,
             margin_min=.15, max_age_s=.75, preserve_fast_obstacles=True)
    p.update(cfg.get('dual_model', {}))
    for key in ('rate_hz', 'max_age_s'):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError('dual_model.' + key + ' must be positive')
    for key in ('unet_weight', 'confidence_min', 'margin_min'):
        if not math.isfinite(p[key]) or not 0 <= p[key] <= 1:
            raise ValueError('dual_model.' + key + ' must be in [0,1]')
    return p


def semantic_model_id(cfg):
    p = settings(cfg)
    if not p['enabled']:
        return cfg['model_id']
    identity = dict(policy=POLICY, fast=cfg['model_id'], refinement=p)
    return 'dual:' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def softmax(scores):
    scores = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite segmentation scores')
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def fuse_same_frame(fast, slow, image_shape, policy):
    """U-Net: bg/road/blocked/crop/harvested, floor letterbox.
    SegFormer/output: crop/road/harvested/blocked, round letterbox.
    Return normalized log probabilities in the EXISTING 32FC4 contract.
    """
    if fast.shape != (512, 512, 4) or slow.shape != (512, 512, 5):
        raise ValueError('Unexpected dual-model score shape')
    h, w = image_shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError('Invalid source image size')
    scale = min(512 / h, 512 / w)
    uh, uw = max(1, int(h * scale)), max(1, int(w * scale))
    fh, fw = max(1, round(h * scale)), max(1, round(w * scale))
    ut, ul, ft, fl = (512-uh)//2, (512-uw)//2, (512-fh)//2, (512-fw)//2
    fp = softmax(fast)
    up = softmax(slow)[ut:ut+uh, ul:ul+uw]
    up = cv2.resize(up, (fw, fh), interpolation=cv2.INTER_LINEAR)
    order = np.sort(up, axis=2)
    accept = ((up.argmax(2) != 0) & (order[:, :, -1] >= policy['confidence_min'])
              & (order[:, :, -1] - order[:, :, -2] >= policy['margin_min']))
    region = fp[ft:ft+fh, fl:fl+fw]
    if policy['preserve_fast_obstacles']:
        accept &= ~((region.argmax(2) == 3) & (region[:, :, 3] >= .5))
    canonical = up[:, :, [3, 1, 4, 2]]
    canonical /= np.maximum(canonical.sum(2, keepdims=True), 1e-12)
    fused = fp.copy()
    blended = (1-policy['unet_weight']) * region + policy['unet_weight'] * canonical
    fused[ft:ft+fh, fl:fl+fw] = np.where(accept[:, :, None], blended, region)
    changed = fused.argmax(2) != fp.argmax(2)
    return np.log(np.maximum(fused, 1e-12)), dict(
        eligible_fraction=float(accept.mean()),
        changed_fraction=float(changed[ft:ft+fh, fl:fl+fw].mean()),
        policy=POLICY)


class RefinementBuffer:
    """Small ordered source-time queue. Called under the map scheduling lock."""
    def __init__(self, max_age_s, capacity=4):
        self.max_age_ns = int(max_age_s * 1e9)
        self.capacity = capacity
        self.items = OrderedDict()
        self.counts = Counter()

    def add(self, stamp, message, received_ns, committed):
        self.counts['received'] += 1
        if stamp <= committed:
            self.counts['already_selected'] += 1
            return
        self.items[stamp] = (message, received_ns)
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)
            self.counts['capacity_drop'] += 1

    def choose(self, eligible, committed, newest_source, now_ns):
        for t, (_, received) in list(self.items.items()):
            if t <= committed or newest_source-t > self.max_age_ns or now_ns-received > self.max_age_ns:
                del self.items[t]
                self.counts['expired_or_committed'] += 1
        choices = [t for t in self.items if t in eligible]
        if not choices:
            return None
        t = max(choices)
        self.counts['selected'] += 1
        return t, self.items.pop(t)
