"""Budget-matched factorial pilot. The model always predicts four parent classes."""
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
D=Path(__file__).resolve().parent
B=D.parent
sys.path.insert(0,str(B))
from probe import (Probe, digest, read, save, interpolate, interpolation_lut, role_inputs,
                   standardize, terrain_data, bind_inputs)
from camera import load_grid
from fit_probe import journal, write_state
PLAN=read(D/'split_plan.json')
SEEDS=PLAN['seeds']
ARMS=('camera','joint')
CELLS=('old_coarse','old_fine','expanded_coarse','expanded_fine')
LIVE=['epoch','batch','frames','parent_positions','aux_positions_per_fine_model','lr']
class Head(Probe):
    def __init__(self,arm,fine):
        super().__init__(arm)
        self.sub=nn.Linear(48,3) if fine else None
    def auxiliary(self,image,geo):
        cam=self.camera(image)
        terrain=self.lidar(geo) if self.arm=='joint' else torch.zeros_like(cam)
        hidden=self.head[1](self.head[0](torch.cat((cam,terrain),-1)))
        return self.sub(hidden)
def file_signatures():
    old=read(B/'weights_lock.json')
    assert {**bind_inputs(),'training_normalization.json':digest(B/'training_normalization.json')}==old['inputs']
    return {p:digest(D/p) for p in ('train.py','split_plan.json','old_subtypes.txt','new_train_regions.txt',
             'field_regions.txt','new_sensor_manifest.json','label_manifest.json')} | {'parent_protocol':digest(B/'protocol.json'),
             'original_lock':digest(B/'weights_lock.json'),'normalization':digest(B/'training_normalization.json')}
class Inputs:
    def __init__(self):
        rows,targets=role_inputs('train')
        self.n_old=len(rows)
        rows=rows+[dict(sample_id=k) for k in PLAN['train_add']]
        self.n=len(rows)
        norms=read(B/'training_normalization.json');labels=read(D/'label_manifest.json')
        tags={r['id']:r for r in labels['assets'] if r['group'] in ('new','old')}
        news={r['id']:r for r in read(D/'new_sensor_manifest.json') if r['role']=='train_add'}
        self.grids=torch.empty((len(rows)*1369,384),device='cuda')
        self.lookup,self.mix=interpolation_lut()
        loc=[]; lidar=[]; ys=[]; lengths=[];class_old=np.zeros(4,np.int64)
        aux=[[] for _ in range(3)]
        for i,r in enumerate(rows):
            sid=r['sample_id']
            new=i>=self.n_old
            if new:
                base=D/'sensor_cache/samples'/sid
                for key,file in [('grid_sha256','grid.npy'),('terrain_sha256','terrain.npz')]:
                    assert digest(base/file)==news[sid][key]
                grid=np.load(base/'grid.npy')
                flat,geo=terrain_data(base/'terrain.npz')
            else:
                grid=load_grid(sid);flat,geo=terrain_data(B/'terrain_cache'/(sid+'.npz'))
            self.grids[i*1369:(i+1)*1369].copy_(torch.from_numpy(np.array(grid.reshape(-1,384))))
            if sid in tags:
                path=D/'labels'/(sid+'.npz');assert digest(path)==tags[sid]['mask_sha256']
                with np.load(path) as z: sub=z['subtype'].ravel()[flat];parent=z['parent']
                if not new:np.testing.assert_array_equal(parent,targets[i])
                y=parent.ravel()[flat]
            else:
                y=targets[i].ravel()[flat];sub=None
            keep=y<4
            if sub is not None:
                assert (y[sub<3]==3).all()
                for k in range(3):
                    ix=np.flatnonzero((sub[keep]==k))
                    if len(ix):aux[k].append((i,ix+sum(lengths)))
            loc.append(flat[keep]);lidar.append(standardize(geo[keep],norms));ys.append(y[keep]);lengths.append(int(keep.sum()))
            if not new:class_old+=np.bincount(y[keep],minlength=4)
        assert min(lengths)>0
        np.testing.assert_array_equal(class_old,norms['class_counts'])
        self.loc=torch.from_numpy(np.concatenate(loc)).cuda()
        self.geo=torch.from_numpy(np.concatenate(lidar)).cuda()
        self.y=torch.from_numpy(np.concatenate(ys)).cuda()
        self.offset=torch.tensor(np.r_[0,np.cumsum(lengths)[:-1]],device='cuda')
        self.length=torch.tensor(lengths,dtype=torch.long,device='cuda')
        self.weights=torch.tensor(norms['class_weights'],dtype=torch.float32,device='cuda')
        self.aux=aux
        self.aux_tables={}
        for mode in ('old','expanded'):
            table=[]
            for group in aux:
                group=[(i,ix) for i,ix in group if mode=='expanded' or i<self.n_old]
                assert group
                size=torch.tensor([len(ix) for _,ix in group],device='cuda')
                indices=torch.tensor(np.concatenate([ix for _,ix in group]),device='cuda')
                start=torch.cumsum(size,0)-size
                frames=torch.tensor([i for i,_ in group],device='cuda')
                table.append((frames,size,start,indices))
            self.aux_tables[mode]=table
    def features(self,ix,frame):
        pos=self.loc[ix].long()
        ids=self.lookup[pos]+1369*frame[:,None]
        return interpolate(self.grids,ids,self.mix[pos]),self.geo[ix]
    def batch(self,ids,u):
        frame=torch.from_numpy(ids).cuda()
        ix=self.offset[frame,None]+(u*self.length[frame,None]).long()
        cam,geo=self.features(ix.flatten(),frame[:,None].expand_as(ix).reshape(-1))
        return cam,geo,self.y[ix.flatten()].long()
    def auxiliary(self,mode,rng):
        inds=[];frames=[]
        for f,size,start,ix in self.aux_tables[mode]:
            which=torch.randint(len(f),(32,),generator=rng,device='cuda')
            u=torch.rand((32,),generator=rng,device='cuda')
            inds.append(ix[start[which]+(u*size[which]).long()]);frames.append(f[which])
        cam,geo=self.features(torch.cat(inds),torch.cat(frames))
        return cam,geo,torch.arange(3,device='cuda').repeat_interleave(32)
def train(seed,data,sig):
    folder=D/'runs'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        done=read(folder/'complete.json');assert done['inputs']==sig
        for name,h in done['weights'].items():assert digest(folder/(name+'.pt'))==h
        return done
    models={}
    for cell in CELLS:
        for arm in ARMS:
            torch.manual_seed(seed);models[cell+'_'+arm]=Head(arm,cell.endswith('fine')).cuda()
    opt=torch.optim.AdamW([p for m in models.values() for p in m.parameters()],lr=.001,weight_decay=.001)
    ck=folder/'last.pt';last=0
    if ck.exists():
        state=torch.load(ck,map_location='cuda',weights_only=False);assert state['inputs']==sig
        for k,m in models.items():m.load_state_dict(state['models'][k])
        opt.load_state_dict(state['optimizer']);last=state['epoch']
    names=list(models)
    loss_names=[k+'_parent' for k in names]+[k+'_sub' for k in names if '_fine_' in k]
    sf,steps=journal(folder/'steps.csv',LIVE+loss_names,last)
    ef,epochs=journal(folder/'epochs.csv',[f for f in LIVE if f!='batch']+loss_names,last)
    batches=math.ceil(data.n_old/32)
    for epoch in range(last+1,81):
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
        order=rng.permutation(data.n_old);extended=order.copy()
        supplemental_rng=np.random.default_rng(np.random.SeedSequence([101,seed,epoch]))
        replace=supplemental_rng.choice(data.n_old,data.n-data.n_old,replace=False)
        extended[replace]=np.arange(data.n_old,data.n)
        assert len(set(extended.tolist()))==len(extended)
        g=torch.Generator(device='cuda').manual_seed(100000*seed+epoch)
        ag={mode:torch.Generator(device='cuda').manual_seed(100000*seed+epoch+1000000000) for mode in ('old','expanded')}
        sums={k:0. for k in loss_names};mass={k:0. for k in loss_names}
        for batch,j in enumerate(range(0,data.n_old,32),1):
            progress=((epoch-1)*batches+batch-1)/(80*batches-1)
            lr=.0001+.0009*(1+math.cos(math.pi*progress))/2
            for group in opt.param_groups:group['lr']=lr
            u=torch.rand((len(order[j:j+32]),128),device='cuda',generator=g)
            losses={};weight={}
            for mode,idx in [('old',order),('expanded',extended)]:
                ca,ge,y=data.batch(idx[j:j+32],u); aux_ca,aux_ge,sy=data.auxiliary(mode,ag[mode])
                w=float(data.weights[y].sum().item())
                for fine in ('coarse','fine'):
                    for arm in ARMS:
                        name='_'.join((mode,fine,arm));m=models[name]
                        losses[name+'_parent']=F.cross_entropy(m(ca,ge),y,weight=data.weights)
                        weight[name+'_parent']=w
                        if fine=='fine':
                            losses[name+'_sub']=F.cross_entropy(m.auxiliary(aux_ca,aux_ge),sy)
                            weight[name+'_sub']=len(sy)
            opt.zero_grad(set_to_none=True)
            total=torch.stack([v*.2 if k.endswith('_sub') else v for k,v in losses.items()]).sum()
            total.backward();opt.step()
            values=torch.stack(list(losses.values())).detach().cpu().tolist();values=dict(zip(losses,values))
            assert all(math.isfinite(v) for v in values.values())
            for k,v in values.items():sums[k]+=v*weight[k];mass[k]+=weight[k]
            steps.writerow(dict(epoch=epoch,batch=batch,frames=len(u),parent_positions=u.numel(),
                         aux_positions_per_fine_model=96,lr=lr,**values))
        epochs.writerow(dict(epoch=epoch,frames=len(order),parent_positions=len(order)*128,
                          aux_positions_per_fine_model=batches*96,lr=lr,**{k:sums[k]/mass[k] for k in sums}))
        write_state(ck,dict(inputs=sig,epoch=epoch,models={k:m.state_dict() for k,m in models.items()},optimizer=opt.state_dict()))
        save(D/'progress.json',dict(stage='训练中',seed=seed,epoch=epoch,epochs=80))
        if epoch==1 or epoch%10==0:print(seed,epoch,flush=True)
    sf.close();ef.close()
    original=read(B/'weights_lock.json');match={}
    for arm in ARMS:
        path=B/'runs'/str(seed)/(arm+'.pt');assert digest(path)==original['runs'][str(seed)][arm]
        state=torch.load(path,map_location='cpu',weights_only=False)['model']
        actual=models['old_coarse_'+arm].cpu().state_dict()
        match[arm]=all(torch.equal(v,actual[k]) for k,v in state.items())
    weights={}
    for k,m in models.items():
        path=folder/(k+'.pt');write_state(path,dict(name=k,seed=seed,epoch=80,model=m.state_dict(),inputs=sig))
        weights[k]=digest(path)
    record=dict(seed=seed,epochs=80,steps=batches*80,inputs=sig,weights=weights,original_coarse_state_exact=match)
    save(folder/'complete.json',record)
    return record
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    sig=file_signatures()
    save(D/'progress.json',dict(stage='载入训练数据',seed=None,epoch=0))
    data=Inputs()
    runs={str(s):train(s,data,sig) for s in SEEDS}
    save(D/'weights_lock.json',dict(selection='fixed epoch 80 before scoring any held-out observations',inputs=sig,runs=runs))
    save(D/'progress.json',dict(stage='24 份权重已锁定',seeds=SEEDS,epochs=80))
