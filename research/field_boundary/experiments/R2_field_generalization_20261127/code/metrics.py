"""Measure semantic IoU and typed boundary F1 within two working-resolution pixels."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

def resize(logits,shape):
    return F.interpolate(logits.float(),size=shape,mode='bilinear',align_corners=False)

def losses(output,data):
    sem,edge,aux=output
    labels=data['sem'].long()
    loss_sem=F.cross_entropy(resize(sem,labels.shape[-2:]),labels,ignore_index=255)
    raw=data['edge'].long()
    valid=(raw!=255)[:,None]
    bits=torch.stack([((raw & k)!=0) & (raw!=255) for k in (1,2,4)],dim=1)
    # A one-pixel training band gives the stride-four head support at thin annotated interfaces.
    target=F.max_pool2d(bits.float(),3,stride=1,padding=1).bool() & valid
    z=resize(edge,raw.shape[-2:])
    positive=target.sum((0,2,3)).float()
    negative=valid & ~target
    pterm=(F.softplus(-z)*target).sum((0,2,3))/positive.clamp_min(1)
    nterm=(F.softplus(z)*negative).sum((0,2,3))/negative.sum((0,2,3)).clamp_min(1)
    p=z.sigmoid()*valid
    dice=1-(2*(p*target).sum((0,2,3))+1)/(p.sum((0,2,3))+positive+1)
    has=(positive>0).float()
    boundary=.4*((pterm*has).sum()/has.sum().clamp_min(1)+nterm.mean())+.2*(dice*has).sum()/has.sum().clamp_min(1)
    aux_loss=loss_sem.new_zeros(())
    if aux is not None:
        weak=data['weak'].long()
        aux_loss=F.cross_entropy(aux.float().transpose(1,2),weak,ignore_index=255,reduction='sum')/(weak!=255).sum().clamp_min(1)
    return loss_sem+.7*boundary+.1*aux_loss

DISK=np.asarray([[int(i*i+j*j<=4) for i in range(-2,3)] for j in range(-2,3)],np.uint8)
def frame_counts(label,truth,pred,edges):
    valid=label!=255
    cm=np.bincount(label[valid].astype(int)*4+pred[valid],minlength=16).reshape(4,4)
    support=truth!=255
    counts=[]
    for j,b in enumerate((1,2,4)):
        gt=((truth & b)!=0)&support
        output=edges[j]&support
        dgt=cv2.dilate(gt.astype(np.uint8),DISK)>0
        dout=cv2.dilate(output.astype(np.uint8),DISK)>0
        counts.append([int((output&dgt).sum()),int(output.sum()),int((gt&dout).sum()),int(gt.sum())])
    return cm,np.array(counts,np.int64)

def summary(cm,counts):
    iou=np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1)-np.diag(cm),1)
    f=[]
    for pm,pn,gm,gn in counts:
        if gn==0:f.append(None);continue
        p=pm/pn if pn else 0.;r=gm/gn
        f.append(float(2*p*r/(p+r)) if p+r else 0.)
    return dict(miou=float(iou.mean()),iou=iou.tolist(),class_support=cm.sum(1).tolist(),boundary_f1=f,
                boundary_macro_f1=float(np.mean([v for v in f if v is not None])),boundary_counts=counts.tolist())

def metric_selfcheck():
    z=np.zeros((16,16),np.uint8);gt=z.copy();gt[8,8]=1
    for delta,want in ((0,1.),(2,1.),(3,0.)):
        p=np.zeros((3,16,16),bool);p[0,8,8+delta]=True
        cm,c=frame_counts(z,gt,z,p);assert summary(cm,c)['boundary_f1']==[want,None,None]
    gt[0,0]=255;p=np.zeros((3,16,16),bool);p[0,0,0]=True;_,c=frame_counts(z,gt,z,p);assert c[0,1]==0
