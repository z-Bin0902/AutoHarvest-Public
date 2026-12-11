"""Bounded asynchronous 1 Hz U-Net worker. Fast inference never joins this worker."""
from pathlib import Path
import sys
import threading
import time
import traceback
import numpy as np
from PIL import Image as PILImage
from bindings import sha
from dual_fusion import fuse_same_frame


class UNetPredictor:
    def __init__(self, policy):
        import torch
        self.torch = torch
        root = Path(policy['source_root'])
        if sha(policy['weights']) != policy['weights_sha256']:
            raise ValueError('U-Net checkpoint hash mismatch')
        if sha(root/'nets/unet.py') != policy['architecture_sha256']:
            raise ValueError('U-Net architecture hash mismatch')
        sys.path.insert(0, str(root))
        from nets.unet import Unet
        self.model = Unet(num_classes=5, pretrained=False, backbone='vgg')
        self.model.load_state_dict(torch.load(policy['weights'], map_location='cpu', weights_only=True), strict=True)
        self.model.eval().cuda().half()
        self.stream = torch.cuda.Stream(priority=0)
        self.stream.wait_stream(torch.cuda.current_stream())
        self.info = dict(architecture='U-Net VGG', precision='FP16', weights=policy['weights'],
                         weights_sha256=policy['weights_sha256'],
                         classes=['background', 'road', 'blocked', 'crop', 'harvested'])
        for _ in range(3):
            self.forward(np.zeros((512, 512, 3), np.uint8))

    def forward(self, rgb):
        torch = self.torch
        h, w = rgb.shape[:2]
        scale = min(512/h, 512/w)
        nw, nh = max(1, int(w*scale)), max(1, int(h*scale))
        canvas = PILImage.new('RGB', (512, 512), (128, 128, 128))
        canvas.paste(PILImage.fromarray(rgb).resize((nw, nh), PILImage.Resampling.BICUBIC),
                     ((512-nw)//2, (512-nh)//2))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1).copy() / 255.
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            x = torch.from_numpy(x[None]).to(device='cuda', dtype=torch.float16)
            result = self.model(x)[0].permute(1, 2, 0).float().contiguous().cpu().numpy()
        self.stream.synchronize()
        return result


class RefinementWorker:
    def __init__(self, predictor, policy, publish, failure):
        self.predictor, self.policy, self.publish, self.on_failure = predictor, policy, publish, failure
        self.condition = threading.Condition()
        self.pending = None
        self.finished = False
        self.replaced = 0
        self.thread = threading.Thread(target=self.run, name='UNet-refinement')
        self.thread.start()

    def offer(self, item):
        with self.condition:
            if self.finished:
                return
            self.replaced += int(self.pending is not None)
            self.pending = item
            self.condition.notify_all()

    def run(self):
        next_due = 0.
        try:
            while True:
                with self.condition:
                    while not self.finished and (self.pending is None or time.monotonic() < next_due):
                        self.condition.wait(max(.001, next_due-time.monotonic()) if self.pending is not None else .1)
                    if self.finished:
                        return
                    header, stamp, rgb, fast, receipt = self.pending
                    self.pending = None
                started = time.monotonic_ns()
                next_due = time.monotonic() + 1/self.policy['rate_hz']
                if started-receipt > self.policy['max_age_s']*1e9:
                    continue
                slow = self.predictor.forward(rgb)
                predicted = time.monotonic_ns()
                fused, details = fuse_same_frame(fast, slow, rgb.shape, self.policy)
                done = time.monotonic_ns()
                if self.finished:
                    return
                self.publish(header, stamp, fused, dict(details,
                    receive_to_publish_ms=(done-receipt)/1e6,
                    unet_preprocess_inference_ms=(predicted-started)/1e6,
                    fusion_ms=(done-predicted)/1e6,
                    expired=done-receipt > self.policy['max_age_s']*1e9,
                    published_mono_ns=done, replaced_pending=self.replaced))
        except Exception:
            with self.condition:
                self.finished = True
                self.pending = None
            self.on_failure(traceback.format_exc())

    def close(self):
        with self.condition:
            self.finished = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise RuntimeError('U-Net worker failed to stop')
