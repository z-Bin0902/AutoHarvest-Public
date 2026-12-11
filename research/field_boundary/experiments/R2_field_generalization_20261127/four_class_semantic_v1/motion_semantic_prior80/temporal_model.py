"""Masked fusion of a fixed previous semantic posterior and live spatial segmentation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment import HERE, METHODS, teacher_file
from semantic_data import Frames
from semantic_model import FourClassNet

H, W = 320, 416


class HistoryFrames(Frames):
    def __init__(self,role,seed,protocol,lock):
        super().__init__(role,'spatial',protocol,lock)
        def load(row):
            with np.load(HERE/'geometry'/(row['sample_id']+'.npz'),allow_pickle=False) as f:
                keys,delta = f['keys'],f['delta']
                assert len(keys)==len(delta) and delta.shape==(len(keys),2)
                assert len(keys)==0 or row['previous_camera_stamp_ns'] is not None
                return keys,delta
        with ThreadPoolExecutor(max_workers=4) as pool:
            geo = list(pool.map(load,self.rows))
        self.history_lengths = np.array([len(k) for k,_ in geo])
        n = max(1,int(self.history_lengths.max()))
        keys = np.full((self.size,n),-1,np.int32)
        delta = np.zeros((self.size,n,2),np.float16)
        for i,(k,d) in enumerate(geo):
            keys[i,:len(k)],delta[i,:len(k)]=k,d
        self.history_keys = torch.from_numpy(keys).cuda()
        self.history_delta = torch.from_numpy(delta).cuda()
        array = np.load(teacher_file(seed,role),allow_pickle=False)
        assert array.shape==(self.size,4,H//4,W//4)
        self.history_logits = torch.from_numpy(array).cuda()

    def batch(self,indices,augmentation=None):
        data = super().batch(indices,augmentation)
        ids = torch.as_tensor(indices,device='cuda',dtype=torch.long)
        count = max(1,int(self.history_lengths[indices].max()))
        data['history_keys'] = self.history_keys[:,:count].index_select(0,ids)
        data['history_delta'] = self.history_delta[:,:count].index_select(0,ids)
        data['history_logits'] = self.history_logits.index_select(0,ids)
        return data


class TemporalNet(nn.Module):
    def __init__(self,method,seed,protocol):
        super().__init__()
        assert method in METHODS
        self.method = method
        self.current = FourClassNet('spatial',seed,protocol)
        self.gate = nn.Sequential(nn.Linear(9,16),nn.GELU(),nn.Linear(16,1))
        nn.init.constant_(self.gate[-1].bias,-1.5)
        if method=='attention':
            self.query = nn.Linear(4,12,bias=False)
            self.key = nn.Linear(4,12,bias=False)
            self.position = nn.Parameter(torch.tensor([0.,0.,0.,0.,1.,0.,0.,0.,0.]))
        steps = (-2,0,2) if method=='attention' else (0,)
        self.register_buffer('offsets',torch.tensor([(x,y) for y in steps for x in steps],dtype=torch.float32),
                             persistent=False)

    def forward(self,d,details=False):
        logits = self.current(d)
        keys = d['history_keys'].long()
        keep = keys>=0
        idx = keys.clamp_min(0)
        xy = torch.stack((idx%W,torch.div(idx,W,rounding_mode='floor')),-1).float()
        source = xy if self.method=='copy' else xy+d['history_delta'].float()
        # Float16 displacement storage may move an edge sample by <0.02 px.
        source = torch.stack((source[...,0].clamp(0,W-1),source[...,1].clamp(1,H-2)),-1)
        coords = source[:,:,None,:]+self.offsets
        inside = ((coords[...,0]>=0)&(coords[...,0]<=(W-1))&
                  (coords[...,1]>=1)&(coords[...,1]<=(H-2)))
        grid = 2*(coords+.5)/coords.new_tensor([W,H])-1
        past = F.interpolate(d['history_logits'].float(),size=(H,W),mode='bilinear',align_corners=False).softmax(1)
        sampled = F.grid_sample(past,grid,align_corners=False,mode='bilinear').permute(0,2,3,1)
        flat = logits.permute(0,2,3,1).reshape(-1,4)
        absolute = idx + torch.arange(len(idx),device=idx.device)[:,None]*W*H
        local = flat[absolute]
        current_prob = local.softmax(-1)
        if self.method=='attention':
            scores = (self.query(current_prob)[:,:,None,:]*self.key(sampled)).sum(-1).float()/(12**.5)
            scores = (scores+self.position).masked_fill(~inside,-1.e4)
            prior = (scores.softmax(-1)[...,None]*sampled).sum(-2)
        else:
            prior = sampled[:,:,0]
        agreement = 1-.5*(current_prob-prior).abs().sum(-1,keepdim=True)
        gate_logit = self.gate(torch.cat((current_prob,prior,agreement),-1)).float()
        mixed_logprob = torch.logaddexp(local.log_softmax(-1)+F.logsigmoid(-gate_logit),
                                        prior.clamp_min(1.e-30).log()+F.logsigmoid(gate_logit))
        mixed = mixed_logprob + local.logsumexp(-1,keepdim=True)
        output = flat.index_copy(0,absolute[keep],mixed[keep])
        output = output.reshape(len(idx),H,W,4).permute(0,3,1,2)
        if details:
            return output,logits,prior,gate_logit.sigmoid().squeeze(-1),keep
        return output
