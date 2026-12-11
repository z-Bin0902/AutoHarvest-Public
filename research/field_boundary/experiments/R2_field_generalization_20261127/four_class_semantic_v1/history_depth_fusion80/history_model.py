"""The local-depth model with one independent channel for earlier LiDAR measurements."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from history_spec import OUT, digest, read
from pixel_model import PixelFrames,PixelNet,joined_channels


class HistoryFrames(PixelFrames):
    def __init__(self,role,method,protocol,lock):
        assert method=='history'
        super().__init__(role,'local_fill',protocol,lock)
        index=read(OUT/'cache_index.json')
        history=np.zeros((self.size,320,416),dtype=np.float16)
        def load_one(item):
            i,row=item
            sid=row['sample_id']
            meta=index[sid]
            path=OUT/'history_pixels'/(sid+'.npz')
            assert meta['role']==role and meta['sha256']==digest(path)
            with np.load(path,allow_pickle=False) as z:
                use=z['visual']!=2
                key=z['cell'][use]
                history[i].ravel()[key]=z['depth'][use]
                assert len(key)==meta['kept'] and np.all(history[i].ravel()[key]>0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(load_one,enumerate(self.rows)))
        self.tensors['history_depth']=torch.from_numpy(history).cuda()


class HistoryNet(PixelNet):
    def __init__(self,method,seed,protocol):
        assert method=='history'
        super().__init__('local_fill',seed,protocol)
        port=self.backbone.encoder.patch_embeddings[0]
        former=port.proj
        assert former.in_channels==8 and former.groups==1
        extra=nn.Conv2d(9,former.out_channels,former.kernel_size,stride=former.stride,padding=former.padding,
                        dilation=former.dilation,padding_mode=former.padding_mode)
        with torch.no_grad():
            extra.weight.zero_()
            extra.weight[:,:8].copy_(former.weight)
            extra.bias.copy_(former.bias)
        port.proj=extra

    def forward(self,data):
        base=joined_channels(data,self.mean,self.std)
        extra=data['history_depth'].unsqueeze(1).float()
        inputs=torch.cat((base,extra),dim=1).contiguous(memory_format=torch.channels_last)
        layers=self.backbone(inputs,output_hidden_states=True,return_dict=True).hidden_states
        logits,_,_=self.decoder(layers,data,None)
        return F.interpolate(logits.float(),size=(320,416),mode='bilinear',align_corners=False)
