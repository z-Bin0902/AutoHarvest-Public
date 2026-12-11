"""Keep the two original entry points; widen only the radar input convolution."""
import torch
from torch import nn
from fusion_data import COLUMNS
from models import FusionNet as OriginalFusion

class FusionNet(OriginalFusion):
    def __init__(self,arm,seed):
        super().__init__(arm,seed)
        old=self.radar[0]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+901)
            new=nn.Conv2d(len(COLUMNS),old.out_channels,old.kernel_size,stride=old.stride,
                          padding=old.padding,bias=False)
            if arm=="F":
                nn.init.zeros_(new.weight)
            self.radar[0]=new

