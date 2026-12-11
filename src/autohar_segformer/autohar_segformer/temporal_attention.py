"""Small causal feature-attention experiment inspired by CFFM, not its reproduction.

The SegFormer checkpoint stays frozen. This branch adds four-class residual
logits using its pooled pre-classifier features; no optical flow or pseudo GT.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class TemporalResidual(nn.Module):
    def __init__(self, channels=256, dimension=64, heads=4, query_size=32,
                 memory_sizes=(16, 8), position_penalty=16.0):
        super().__init__()
        if dimension % heads or len(memory_sizes) != 2:
            raise ValueError('two memory scales and divisible attention dimensions required')
        self.channels, self.dimension, self.heads = channels, dimension, heads
        self.query_size, self.memory_sizes = query_size, tuple(memory_sizes)
        self.norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, dimension)
        self.key = nn.Linear(channels, dimension)
        self.value = nn.Linear(channels, dimension)
        self.age_embedding = nn.Parameter(torch.zeros(2, channels))
        self.output = nn.Conv2d(dimension, 4, 1)
        # Only the final projection is zero: first update can train it, then Q/K/V.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        def positions(size):
            c = (torch.arange(size, dtype=torch.float32) + .5) / size
            y, x = torch.meshgrid(c, c, indexing='ij')
            return torch.stack((y, x), -1).reshape(-1, 2)
        q = positions(query_size)
        k = torch.cat([positions(n) for n in memory_sizes])
        bias = -position_penalty * ((q[:, None] - k[None])**2).sum(-1)
        self.register_buffer('position_bias', bias, persistent=True)

    def forward(self, current, histories):
        if current.ndim != 4 or current.shape[1] != self.channels:
            raise ValueError('current features must be BxCxHxW')
        if len(histories) > 2:
            raise ValueError('at most two strictly earlier frames')
        batch = current.shape[0]
        # Exact baseline fallback until a complete, validated causal window exists.
        if len(histories) < 2:
            return current.new_zeros((batch, 4, self.query_size, self.query_size))
        memories = []
        for age, (history, size) in enumerate(zip(histories, self.memory_sizes)):
            if history.shape != current.shape:
                raise ValueError('history shape changed; reset before inference')
            t = F.adaptive_avg_pool2d(history, (size, size)).flatten(2).transpose(1, 2)
            memories.append(t + self.age_embedding[age])
        memory = self.norm(torch.cat(memories, 1))
        q = self.norm(F.adaptive_avg_pool2d(current, self.query_size).flatten(2).transpose(1, 2))
        def split(t):
            return t.reshape(batch, -1, self.heads, self.dimension // self.heads).transpose(1, 2)
        query, key, value = split(self.query(q)), split(self.key(memory)), split(self.value(memory))
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.dimension // self.heads)
        scores = scores + self.position_bias[None, None]
        context = (scores.softmax(-1) @ value).transpose(1, 2).reshape(batch, -1, self.dimension)
        context = context.transpose(1, 2).reshape(batch, self.dimension, self.query_size, self.query_size)
        return self.output(context)


def fused_logits(adapter, current, histories, base_logits):
    residual = adapter(current, histories)
    return base_logits + F.interpolate(residual, base_logits.shape[-2:], mode='bilinear', align_corners=False)


def valid_past_frames(current, candidates, max_gap_s=.25):
    """Choose only t-1,t-2 records; callers cache untouched base features.

    Records require sequence_id, header_ns, shape_hw. Reject a discontinuity;
    never substitute a future or duplicated current image as real history.
    """
    chosen = []
    previous_stamp = current['header_ns']
    for row in reversed(candidates[-2:]):
        age = (current['header_ns'] - row['header_ns']) / 1e9
        if (row['sequence_id'] != current['sequence_id'] or
                row['shape_hw'] != current['shape_hw'] or
                not 0 < age <= max_gap_s or row['header_ns'] >= previous_stamp):
            return []
        chosen.append(row)
        previous_stamp = row['header_ns']
    return chosen
