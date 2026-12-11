"""Score each epoch on the same frozen, class-specific southern review regions."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'code'))
from common import BASE, load
from evaluate_pair import boundary_counts, read_reference, scores
sys.path.insert(0,str(BASE/'code'))
import run_experiment as fit


def loss_totals(sem_logits,edge_logits,labels,truth,area):
    semantic=F.cross_entropy(sem_logits,labels.long(),ignore_index=255,reduction='sum')
    semantic_totals=torch.stack((semantic,(labels!=255).sum().to(semantic.dtype)))
    positive=F.max_pool2d(truth.float(),3,stride=1,padding=1).bool() & area
    negative=area & ~positive
    prob=edge_logits.sigmoid()*area
    values=(positive,negative,F.softplus(-edge_logits)*positive,F.softplus(edge_logits)*negative,
            prob,prob*positive)
    edge_totals=torch.stack([v.sum((0,2,3),dtype=torch.float32) for v in values])
    return semantic_totals.double().cpu().numpy(),edge_totals.double().cpu().numpy()


def combine_loss(sem,edge):
    semantic=sem[0]/sem[1]
    positive,negative,pos_loss,neg_loss,prob,overlap=edge
    has=positive>0
    dice=1-(2*overlap+1)/(prob+positive+1)
    pos_term=(pos_loss/np.maximum(positive,1))[has].sum()/max(int(has.sum()),1)
    neg_term=(neg_loss/np.maximum(negative,1)).mean()
    dice_term=dice[has].sum()/max(int(has.sum()),1)
    boundary=.4*(pos_term+neg_term)+.2*dice_term
    return dict(joint=float(semantic+.7*boundary),semantic=float(semantic),boundary=float(boundary))


def check_masked_loss():
    rng=torch.Generator().manual_seed(410)
    sem=torch.randn((2,4,9,11),generator=rng);edge=torch.randn((2,3,9,11),generator=rng)
    lab=torch.randint(4,(2,9,11),generator=rng);lab[:,0]=255
    bits=torch.randint(8,(2,9,11),generator=rng);bits[:,:,0]=255
    area=(bits!=255)[:,None].expand(-1,3,-1,-1)
    gt=torch.stack([(bits&bit)!=0 for bit in (1,2,4)],dim=1)&area
    official=float(fit.losses((sem,edge,None),{'sem':lab,'edge':bits}))
    out=combine_loss(*loss_totals(sem,edge,lab,gt,area))
    assert abs(official-out['joint'])<2e-6
    restricted=area.clone();restricted[:,1]=False
    first=combine_loss(*loss_totals(sem,edge,lab,gt&restricted,restricted))
    changed=edge.clone();changed[:,1]+=900
    second=combine_loss(*loss_totals(sem,changed,lab,gt&restricted,restricted))
    assert first==second


class SouthernValidation:
    def __init__(self):
        self.lock,reviews=read_reference()
        rgb=[];sem=[];gt=[];area=[]
        self.ids=list(reviews)
        self.review_ids=[]
        for sid,(rid,session,ref,support) in reviews.items():
            with np.load(BASE/'cache_416x320'/(sid+'.npz')) as f:
                rgb.append(f['rgb']);sem.append(f['sem'])
            self.review_ids.append(rid);gt.append(ref);area.append(support)
        self.images=torch.from_numpy(np.stack(rgb)).cuda()
        self.semantic=np.stack(sem)
        self.labels=torch.from_numpy(self.semantic).cuda()
        self.truth=np.stack(gt)
        self.area=np.stack(area)
        self.ground=torch.from_numpy(self.truth).cuda()
        self.valid=torch.from_numpy(self.area).cuda()
        assert len(self.ids)==36 and set(self.ids)<=set(load(BASE/'split/cohorts.json')['validation'])

    @torch.inference_mode()
    def evaluate(self,head,encoder):
        head.eval();encoder.eval()
        sem_tot=np.zeros(2,np.float64);edge_tot=np.zeros((6,3),np.float64)
        cm=np.zeros((4,4),np.int64);typed=np.zeros((3,4),np.int64)
        frames=[]
        for start in range(0,len(self.ids),fit.BATCH):
            ix=slice(start,start+fit.BATCH)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                raw_sem,raw_edge,_=fit.forward(head,encoder,{'rgb':self.images[ix]},'fine')
            sm=fit.resize(raw_sem,(320,416));ed=fit.resize(raw_edge,(320,416))
            assert torch.isfinite(sm).all() and torch.isfinite(ed).all()
            ss,ee=loss_totals(sm,ed,self.labels[ix],self.ground[ix],self.valid[ix])
            sem_tot+=ss;edge_tot+=ee
            pred=sm.argmax(1).byte().cpu().numpy()
            output=(ed>=0).cpu().numpy()
            for i,(label,p,e,ref,area) in enumerate(zip(self.semantic[ix],pred,output,self.truth[ix],self.area[ix])):
                ok=label!=255
                matrix=np.bincount(label[ok].astype(int)*4+p[ok],minlength=16).reshape((4,4))
                counts=boundary_counts(ref,area,e)
                cm+=matrix;typed+=counts
                frames.append(dict(review_id=self.review_ids[start+i],counts=counts.tolist(),semantic_confusion=matrix.tolist()))
        assert typed[:,3].tolist()==[self.lock['support'][k]['reference_pixels'] for k in ('cut','road','blocked')]
        values=np.array([scores(v) for v in typed])
        iou=np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1)-np.diag(cm),1)
        return dict(loss=combine_loss(sem_tot,edge_tot),semantic_miou=float(iou.mean()),semantic_iou=iou.tolist(),
                    semantic_confusion=cm.tolist(),boundary_precision=values[:,0].tolist(),boundary_recall=values[:,1].tolist(),
                    boundary_f1=values[:,2].tolist(),boundary_macro_f1=float(values[:,2].mean()),boundary_counts=typed.tolist()),frames
