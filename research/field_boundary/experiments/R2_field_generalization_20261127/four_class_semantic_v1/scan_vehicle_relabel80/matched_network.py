"""Match learnable radar parameter counts when widening the archived networks to 32 input channels."""
import torch
from torch import nn
from fusion_network import FusionNet as UnchangedFront
from fusion_data import signature as base_signature
from paths import HERE,digest

class FusionNet(UnchangedFront):
    def __init__(self,arm,seed):
        super().__init__(arm,seed)
        if arm=="M":
            features=self.radar[0].in_channels
            assert features==32
            # Scale the second radar width by the same factor as the input-channel count.
            # 32*4*49 + 4*224*9 + 224*160 = 32*32*49 in the front branch.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+901)
                self.radar=nn.Sequential(nn.Conv2d(features,4,7,stride=4,padding=3,bias=False),nn.GELU(),
                    nn.Conv2d(4,224,3,stride=2,padding=1,bias=False),nn.GELU(),
                    nn.AvgPool2d(3,stride=2,padding=1),nn.Conv2d(224,160,1,bias=False))
                nn.init.zeros_(self.radar[-1].weight)
        assert sum(v.numel() for v in self.radar.parameters())==50176

def signature(arm,seed):
    result=base_signature(arm,seed)
    if arm=="M":
        result["matched_middle"]={n:digest(HERE/n) for n in ("matched_network.py","fit_middle.py","verify_matched.py","参数配平核验.json")}
    return result

