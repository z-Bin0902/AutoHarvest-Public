"""Shared SegFormer-B0 image encoder, sparse local fusion and dense prediction heads."""
import hashlib, json, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerForSemanticSegmentation
from geo_inventory import DATA,OUT
from prepare_cache import GRID_W,GRID_H,WIDTH,HEIGHT
SOURCE=DATA/'ws_AutoHar_v2.0/data_o/models/segformer-b0-ade20k'
EXPECTED='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'
def encoder():
    manifest=json.loads((SOURCE/'download_manifest.json').read_text())
    assert manifest['model_id']=='nvidia/segformer-b0-finetuned-ade-512-512'
    assert hashlib.sha256((SOURCE/'model.safetensors').read_bytes()).hexdigest()==EXPECTED==manifest['sha256']['model.safetensors']
    model=SegformerForSemanticSegmentation.from_pretrained(str(SOURCE),local_files_only=True,use_safetensors=True)
    return model.segformer
def normalize(image):
    image=image.permute(0,3,1,2).float()/255.
    mean=image.new_tensor([.485,.456,.406])[None,:,None,None]
    std=image.new_tensor([.229,.224,.225])[None,:,None,None]
    return (image-mean)/std
def features(enc,image):
    return list(enc(normalize(image),output_hidden_states=True,return_dict=True).hidden_states)

def neighbors(tokens,idx):
    offset=torch.arange(len(tokens),device=tokens.device)[:,None,None]*tokens.shape[1]
    return tokens.flatten(0,1)[idx.clamp_min(0).long()+offset]

def attend(queries,keys,values,valid):
    # Query-to-neighbour softmax with four independent heads; empty neighbourhoods contribute zero.
    b,n,k,c=keys.shape
    dim=c//4
    scores=(queries.reshape(b,n,1,4,dim)*keys.reshape(b,n,k,4,dim)).sum(-1)/dim**.5
    keep=valid[...,None]
    scores=scores.float().masked_fill(~keep,-1.e4)
    weights=torch.softmax(scores,dim=2)*keep
    weights=weights/weights.sum(2,keepdim=True).clamp_min(1.e-8)
    return (weights.to(values.dtype)[...,None]*values.reshape(b,n,k,4,dim)).sum(2).reshape(b,n,c)

class PointFusion(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.embed=nn.Sequential(nn.Linear(17,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,32))
        self.classify=nn.Linear(32,4)
        self.out=nn.Linear(32,160,bias=False)
        self.spatial=variant in ('spatial','full')
        if self.spatial:
            self.patch=nn.Linear(160,32)
            self.point_query=nn.Linear(32,32,bias=False)
            self.patch_key=nn.Linear(32,32,bias=False)
            self.patch_query=nn.Linear(32,32,bias=False)
            self.point_key=nn.Linear(32,32,bias=False)
        self.strength=nn.Parameter(torch.tensor(.1))
    def forward(self,stage,data):
        pt=self.embed(data['point'].to(stage.dtype))
        patch=stage.flatten(2).transpose(1,2)
        back=data['patch_to_point']
        if self.spatial:
            img=self.patch(patch)
            link=data['point_to_patch']
            pt=pt+attend(self.point_query(pt),neighbors(self.patch_key(img),link),neighbors(img,link),link>=0)
            gather=neighbors(pt,back)
            extra=attend(self.patch_query(img),neighbors(self.point_key(pt),back),gather,back>=0)
        else:
            gather=neighbors(pt,back)
            mask=(back>=0)[...,None]
            extra=(gather*mask).sum(2)/mask.sum(2).clamp_min(1)
        mixed=(patch+self.strength*self.out(extra)).transpose(1,2).reshape_as(stage)
        return mixed,self.classify(pt)

class DenseModel(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.align=nn.ModuleList([nn.Conv2d(c,48,1) for c in (32,64,160,256)])
        self.decode=nn.Sequential(nn.Conv2d(192,64,1,bias=False),nn.GroupNorm(8,64),nn.GELU(),
                                  nn.Conv2d(64,64,3,padding=1,groups=64,bias=False),nn.Conv2d(64,64,1),nn.GELU())
        self.semantic=nn.Conv2d(64,4,1)
        self.edge=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,3,1))
        if variant!='rgb':self.sparse=PointFusion(variant)
        if variant=='full':
            self.gate=nn.Sequential(nn.Conv2d(321,32,1),nn.GELU(),nn.Conv2d(32,1,1))
            self.history=nn.Conv2d(160,160,1,bias=False)
            y,x=torch.meshgrid(torch.arange(GRID_H),torch.arange(GRID_W),indexing='ij')
            self.register_buffer('centers',torch.stack((x,y),-1).float()[None],persistent=False)
    def forward(self,current,data,previous=None):
        pyramid=list(current);aux=None
        if self.variant!='rgb':
            pyramid[2],aux=self.sparse(pyramid[2],data)
        if self.variant=='full':
            b=len(pyramid[2]);stage=pyramid[2]
            delta=data['motion'].float().reshape(b,GRID_H,GRID_W,2)
            grid=2*(self.centers+delta+.5)/delta.new_tensor([GRID_W,GRID_H])-1
            warped=F.grid_sample(previous.float(),grid,align_corners=False,mode='bilinear',padding_mode='zeros').to(stage.dtype)
            measured=data['confidence'].reshape(b,1,GRID_H,GRID_W).to(stage.dtype)
            within=((grid.abs()<=1).all(-1))[:,None]
            gate=torch.sigmoid(self.gate(torch.cat((stage,warped-stage,measured),1)))
            pyramid[2]=stage+(measured*within*gate)*self.history(warped-stage)
        size=pyramid[0].shape[-2:]
        scales=[F.interpolate(layer(x),size=size,mode='bilinear',align_corners=False) for layer,x in zip(self.align,pyramid)]
        d=self.decode(torch.cat(scales,1))
        return self.semantic(d),self.edge(d),aux
