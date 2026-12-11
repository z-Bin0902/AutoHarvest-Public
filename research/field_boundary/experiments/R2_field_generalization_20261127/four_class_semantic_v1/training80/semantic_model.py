"""Use only the four semantic outputs of the shared AutoHar image/fusion decoder."""
import hashlib
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from files import ROOT

sys.path.insert(0, str(ROOT.parent / 'code'))
from paper_model import DenseModel, encoder

class FourClassNet(nn.Module):
    def __init__(self, method, seed, protocol):
        super().__init__()
        variant = {'rgb': 'rgb', 'lidar_projected': 'rgb', 'early': 'early',
                   'spatial': 'spatial', 'two_frame': 'full', 'pose_temporal': 'full'}[method]
        self.backbone = encoder()
        # Construct shared decoder weights first from the same seed in all six methods.
        torch.manual_seed(seed)
        self.decoder = DenseModel(variant)
        self.decoder.edge = nn.Identity()
        if hasattr(self.decoder, 'sparse'):
            self.decoder.sparse.classify = nn.Identity()
        self.temporal = variant == 'full'
        net = protocol['network']
        self.register_buffer('mean', torch.tensor(net['input_normalization_rgb_mean'])[None, :, None, None])
        self.register_buffer('std', torch.tensor(net['input_normalization_rgb_std'])[None, :, None, None])
        assert self.decoder.semantic.out_channels == 4

    def forward(self, data):
        image = data['rgb']
        count = len(image)
        if self.temporal:
            image = torch.cat((image, data['prev']))
        normalized = (image.permute(0, 3, 1, 2) - self.mean) / self.std
        layers = self.backbone(normalized, output_hidden_states=True, return_dict=True).hidden_states
        previous = layers[2][count:] if self.temporal else None
        current = [x[:count] for x in layers] if self.temporal else layers
        logits, _, _ = self.decoder(current, data, previous)
        return F.interpolate(logits.float(), size=(320, 416), mode='bilinear', align_corners=False)

    def common_initialization(self):
        h = hashlib.sha256()
        for name, value in self.state_dict().items():
            if name.startswith(('backbone.', 'decoder.align.', 'decoder.decode.', 'decoder.semantic.')):
                h.update(name.encode())
                h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
