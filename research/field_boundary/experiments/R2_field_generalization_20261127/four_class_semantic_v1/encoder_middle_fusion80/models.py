"""Compare first-projection fusion with injection between SegFormer stages 3 and 4."""
import torch
from torch import nn

import config  # Install the frozen paired study's import paths before loading its modules.
from paired_model import PairedNet, resize


class FusionNet(PairedNet):
    def __init__(self, arm, seed):
        super().__init__("A", seed)
        if arm not in ("F", "M"):
            raise ValueError(arm)
        self.arm = arm
        # Both extra branches belong to the decoder/fusion optimizer group.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 901)
            if arm == "F":
                self.radar = nn.Sequential(nn.Conv2d(4, 32, 7, stride=4, padding=3, bias=False))
            else:
                self.radar = nn.Sequential(
                    nn.Conv2d(4, 4, 7, stride=4, padding=3, bias=False), nn.GELU(),
                    nn.Conv2d(4, 28, 3, stride=2, padding=1, bias=False), nn.GELU(),
                    nn.AvgPool2d(3, stride=2, padding=1),
                    nn.Conv2d(28, 160, 1, bias=False),
                )
            nn.init.zeros_(self.radar[-1].weight)

    def encode(self, rgb, geometry):
        state = (rgb.permute(0, 3, 1, 2) - self.current.mean) / self.current.std
        residual = self.radar(geometry.to(state.dtype))
        encoder = self.current.backbone.encoder
        pyramid = []
        for idx, (embedding, blocks, norm) in enumerate(zip(encoder.patch_embeddings, encoder.block,
                                                            encoder.layer_norm)):
            if idx == 0 and self.arm == "F":
                # The RGB convolution retains its original bias. The new four input
                # kernels enter linearly at exactly the same pre-normalization point.
                patches = embedding.proj(state) + residual
                height, width = patches.shape[-2:]
                tokens = embedding.layer_norm(patches.flatten(2).transpose(1, 2))
            else:
                tokens, height, width = embedding(state)
            for block in blocks:
                tokens = block(tokens, height, width, False)[0]
            state = norm(tokens).reshape(len(rgb), height, width, -1).permute(0, 3, 1, 2).contiguous()
            if idx == 2 and self.arm == "M":
                state = state + residual
            # The fused stage-3 map is both a decoder skip and the actual stage-4 input.
            pyramid.append(state)
        return pyramid

    def forward(self, data):
        pyramid = self.encode(data["rgb"], data["geometry"])
        current = self.current.decoder(pyramid, {})[0]
        # The frozen paired study defines this gate in PairedNet.forward rather than
        # a standalone method. Use its inherited modules, mask and identical operations.
        prior = data["history_logits"]
        now, past = current.float().softmax(1), prior.float().softmax(1)
        agreement = 1 - .5 * (now - past).abs().sum(1, keepdim=True)
        gate = resize(self.gate(torch.cat((now, past, agreement), 1))).sigmoid()
        logits = resize(current)
        history = resize(prior).softmax(1)
        prob = torch.lerp(logits.softmax(1), history, gate)
        active = self.content & data["has_history"][:, None, None, None]
        return torch.where(active, prob.clamp_min(1e-30).log(), logits)
