"""Pixel-aligned RGB and actual or locally estimated geometry at the first convolution."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pixel_spec import ARMS, OUT, estimate_path, raster_path, read
from prepare import array_hash
from semantic_data import Frames
from semantic_model import FourClassNet

class PixelFrames(Frames):
    def __init__(self, role, method, protocol, lock):
        assert method in ARMS
        super().__init__(role, 'rgb', protocol, lock)
        index = read(OUT/'cache_index.json')
        shape = (self.size,320,416)
        measured = np.empty((*shape,3),dtype=np.float16)
        estimated = np.empty(shape,dtype=np.float16) if method=='local_fill' else None
        def load_one(item):
            i,row = item
            meta = index[row['sample_id']]
            assert meta['role'] == role
            raster = np.load(raster_path(row),allow_pickle=False)
            assert array_hash(raster) == meta['raster_sha256']
            measured[i] = raster
            if estimated is not None:
                fill = np.load(estimate_path(row),allow_pickle=False)
                assert array_hash(fill) == meta['estimate_sha256']
                estimated[i] = fill
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(load_one,enumerate(self.rows)))
        self.tensors['geometry'] = torch.from_numpy(measured).cuda()
        if estimated is not None:
            self.tensors['estimate'] = torch.from_numpy(estimated).cuda()

def joined_channels(data,mean,std):
    rgb = (data['rgb'].permute(0,3,1,2)-mean)/std
    geom = data['geometry'].permute(0,3,1,2).float()
    depth = geom[:,0:1]
    estimate = data.get('estimate')
    last = torch.zeros_like(depth) if estimate is None else estimate.unsqueeze(1).float()
    return torch.cat((rgb,geom,(depth>0).to(geom.dtype),last),dim=1).contiguous(memory_format=torch.channels_last)

class PixelNet(FourClassNet):
    def __init__(self, method, seed, protocol):
        assert method in ARMS
        super().__init__('rgb',seed,protocol)
        # Hash the exact RGB seed state before expanding only its input convolution.
        self.rgb_hash = super().common_initialization()
        module = self.backbone.encoder.patch_embeddings[0]
        original = module.proj
        assert original.in_channels==3 and original.groups==1 and original.bias is not None
        expanded = nn.Conv2d(8,original.out_channels,original.kernel_size,stride=original.stride,
                             padding=original.padding,dilation=original.dilation,padding_mode=original.padding_mode)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:3].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        module.proj = expanded

    def common_initialization(self):
        return self.rgb_hash

    def forward(self,data):
        inputs = joined_channels(data,self.mean,self.std)
        layers = self.backbone(inputs, output_hidden_states=True, return_dict=True).hidden_states
        logits,_,_ = self.decoder(layers,data,None)
        return F.interpolate(logits.float(),size=(320,416),mode='bilinear',align_corners=False)
