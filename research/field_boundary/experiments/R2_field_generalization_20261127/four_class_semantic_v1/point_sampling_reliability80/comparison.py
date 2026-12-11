"""Current-frame sampling or patch reliability, holding the temporal network fixed in form."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from paths import ARMS, cache_path
from temporal_model import HistoryFrames, TemporalNet

class ReliabilityFusion(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original=original
        self.weight=nn.Linear(4,1)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)

    def multiplier(self, quality):
        gain=2*torch.sigmoid(self.weight(quality))
        return gain*(quality[...,0:1]>0)

    def forward(self, stage, data):
        mixed,aux=self.original(stage,data)
        gain=self.multiplier(data['quality'].to(stage.dtype))
        gain=gain.transpose(1,2).reshape(stage.shape[0],1,stage.shape[2],stage.shape[3])
        return torch.lerp(stage,mixed,gain.to(mixed.dtype)),aux

class ComparisonNet(TemporalNet):
    def __init__(self, arm, seed, protocol):
        if arm not in (*ARMS,'attention'):
            raise ValueError(arm)
        super().__init__('attention',seed,protocol)
        if arm=='quality':
            self.current.decoder.sparse=ReliabilityFusion(self.current.decoder.sparse)

class ComparisonFrames(HistoryFrames):
    def __init__(self, role, seed, protocol, lock, *, arm):
        super().__init__(role,seed,protocol,lock)
        if arm=='attention':
            return
        def fetch(row):
            with np.load(cache_path(row),allow_pickle=False) as f:
                if arm=='quality':
                    return f['quality_center']
                return f['point'],f['point_to_patch'],f['patch_to_point']
        with ThreadPoolExecutor(max_workers=4) as pool:
            sparse=list(pool.map(fetch,self.rows))
        if arm=='quality':
            self.tensors['quality']=torch.from_numpy(np.stack(sparse)).cuda()
            return
        if arm!='spread':
            raise ValueError(arm)
        self.length=np.array([len(x[0]) for x in sparse])
        n=int(self.length.max())
        point=np.zeros((self.size,n,17),np.float16)
        links=np.full((self.size,n,4),-1,np.int16)
        for i,(p,l,_) in enumerate(sparse):
            point[i,:len(p)]=p
            links[i,:len(l)]=l
        slots=np.stack([x[2] for x in sparse])
        for name,x in (('point',point),('point_to_patch',links),('patch_to_point',slots)):
            self.tensors[name]=torch.from_numpy(x).cuda()
