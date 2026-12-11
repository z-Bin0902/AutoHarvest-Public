"""Identical camera history fusion in both arms. Only B constructs a point branch."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study import (BASE, CAMERA, HERE, H, P, W, arr_hash, camera_rows,
                   logits_file, read)
from semantic_model import FourClassNet


def resize(x):
    return F.interpolate(x.float(), (H, W), mode="bilinear", align_corners=False)


def native_logits(model, rgb, extra):
    image = (rgb.permute(0, 3, 1, 2) - model.mean) / model.std
    pyramid = model.backbone(image, output_hidden_states=True, return_dict=True).hidden_states
    return model.decoder(pyramid, extra)[0]


def teacher_model(seed):
    net = FourClassNet("rgb", seed, P)
    state = torch.load(BASE / "rgb" / f"seed_{seed}" / "final_weights.pt", map_location="cpu", weights_only=True)
    assert (state["method"], state["epoch"], state["seed"]) == ("rgb", 80, seed)
    net.load_state_dict(state["model"])
    return net.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def teacher_logits(teacher, pixels):
    rgb = torch.from_numpy(np.ascontiguousarray(pixels)).cuda().float().div_(255.)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        return native_logits(teacher, rgb, {}).half()


class PairedNet(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        assert arm in ("A", "B")
        self.arm = arm
        self.current = FourClassNet("rgb" if arm == "A" else "spatial", seed, P)
        if arm == "B":
            self.current.decoder.sparse.embed[0] = nn.Linear(11, 32)
        # Isolate the gate draw from construction of the additional B-only layers.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 137)
            self.gate = nn.Sequential(nn.Conv2d(9, 16, 1), nn.GELU(), nn.Conv2d(16, 1, 1))
            nn.init.constant_(self.gate[-1].bias, -1.5)
        content = torch.ones(1, 1, H, W, dtype=torch.bool)
        content[:, :, [0, -1], :] = False
        self.register_buffer("content", content, persistent=False)

    def forward(self, data):
        extra = {k: data[k] for k in ("point", "point_to_patch", "patch_to_point")} if self.arm == "B" else {}
        current = native_logits(self.current, data["rgb"], extra)
        prior = data["history_logits"]
        now, past = current.float().softmax(1), prior.float().softmax(1)
        agreement = 1 - .5 * (now - past).abs().sum(1, keepdim=True)
        gate = resize(self.gate(torch.cat((now, past, agreement), 1))).sigmoid()
        logits = resize(current)
        history = resize(prior).softmax(1)
        prob = torch.lerp(logits.softmax(1), history, gate)
        active = self.content & data["has_history"][:, None, None, None]
        return torch.where(active, prob.clamp_min(1e-30).log(), logits)

    def gate_initialization(self):
        return {k: arr_hash(x.detach().cpu().numpy()) for k, x in self.gate.state_dict().items()}


class PairedFrames:
    def __init__(self, role, seed, arm, supervision=True):
        self.rows = read(CAMERA / f"{role}_frames.json")
        self.size = len(self.rows)
        self.length = None
        def tensor(path):
            return torch.from_numpy(np.load(path, allow_pickle=False)).cuda()
        self.inputs = dict(rgb=tensor(CAMERA / f"{role}_rgb.npy"),
                           has_history=tensor(CAMERA / f"{role}_available.npy"),
                           history_logits=tensor(logits_file(seed, role)))
        self.sem = None
        if supervision:
            self.labels = np.load(HERE / "targets" / f"{role}.npy", allow_pickle=False)
            self.sem = torch.from_numpy(self.labels).cuda()
            self.counts = np.array([np.bincount(y.ravel(), minlength=256)[:4] for y in self.labels])
            self.class_mass = self.counts @ np.array(P["objective"]["class_weights"], np.float32).astype(np.float64)
            assert np.all(self.class_mass > 0) and self.labels.shape == (self.size, H, W)
        if arm == "B":
            directory = HERE / "points"
            self.length = np.load(directory / f"{role}_length.npy", allow_pickle=False)
            for name in ("point", "point_to_patch", "patch_to_point"):
                self.inputs[name] = tensor(directory / f"{role}_{name}.npy")

    def batch(self, indices, augmentation=None):
        take = torch.as_tensor(indices, dtype=torch.long, device="cuda")
        limit = int(self.length[indices].max()) if self.length is not None else 0
        data = {}
        for name, value in self.inputs.items():
            if name in ("point", "point_to_patch"):
                value = value[:, :limit]
            data[name] = value.index_select(0, take)
        image = data["rgb"].float().div_(255.)
        if augmentation is not None:
            params = torch.from_numpy(augmentation[indices]).cuda()
            content = image[:, 1:-1]
            content.sub_(.5).mul_(params[:, 0, None, None, None]).add_(.5)
            content.add_(params[:, 1, None, None, None]).clamp_(0., 1.)
        data["rgb"] = image
        if self.sem is not None:
            data["sem"] = self.sem.index_select(0, take)
        return data
