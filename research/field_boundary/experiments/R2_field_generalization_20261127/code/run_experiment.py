"""Run paired, predeclared paper-one development experiments, excluding the northern holdout."""
import argparse,csv,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from geo_inventory import OUT
from prepare_cache import CACHE
from cache_encoder import EMBED
from paper_model import DenseModel,encoder,features,EXPECTED
from metrics import resize,losses,frame_counts,summary,metric_selfcheck
from area_split import write

SEED=2411
BATCH=8
WARM_STEPS=336
FINE_STEPS=168
RUNS=[('rgb','all_train'),('early','all_train'),('spatial','all_train'),('full','all_train'),
      ('full','east_400'),('full','east_more_same'),('full','east_plus_west'),('full','all_october')]
RESULTS=OUT/'runs'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def fix_seed():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
def atomic_pt(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)

class Frames(Dataset):
    def __init__(self,ids,phase,mode):
        self.ids,self.phase,self.mode=ids,phase,mode
    def __len__(self):return len(self.ids)
    def __getitem__(self,k):
        sid=self.ids[k]
        with np.load(CACHE/(sid+'.npz')) as z:
            keys=['sem','edge']
            if self.mode!='rgb':keys+=['point','point_to_patch','patch_to_point','weak']
            if self.mode=='full':keys+=['motion','confidence']
            if self.phase=='fine':
                keys.append('rgb')
                if self.mode=='full':keys.append('prev')
            data={v:z[v] for v in keys}
        if self.phase=='warm':
            with np.load(EMBED/(sid+'.npz')) as f:
                data.update({n:f[n] for n in ('f0','f1','f2','f3')})
                if self.mode=='full':data['previous']=f['previous']
        data['id']=sid
        return data
def collate(rows):
    data={'id':[r['id'] for r in rows]}
    for k in rows[0]:
        if k=='id':continue
        if k in ('point','point_to_patch','weak'):
            a=rows[0][k];n=max(len(r[k]) for r in rows)
            fill={'point':0,'point_to_patch':-1,'weak':255}[k]
            out=np.full((len(rows),n)+a.shape[1:],fill,dtype=a.dtype)
            for i,r in enumerate(rows):out[i,:len(r[k])]=r[k]
        else:out=np.stack([r[k] for r in rows])
        data[k]=torch.from_numpy(out)
    return data
def device(batch):
    return {k:(v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
def forward(head,enc,data,phase):
    if phase=='warm':
        stages=[data['f'+str(j)] for j in range(4)]
        past=data.get('previous')
    elif head.variant=='full':
        n=len(data['rgb'])
        joined=features(enc,torch.cat((data['rgb'],data['prev']),0))
        stages=[x[:n] for x in joined];past=joined[2][n:]
    else:
        stages=features(enc,data['rgb']);past=None
    return head(stages,data,past)

def schedule(n,nsteps,phase):
    rng=np.random.default_rng(SEED+(0 if phase=='warm' else 1001))
    order=[]
    while len(order)<nsteps*BATCH:order.extend(rng.permutation(n).tolist())
    return order[:nsteps*BATCH]
def loader(ids,phase,mode,order=None):
    return DataLoader(Frames(ids,phase,mode),batch_size=BATCH,shuffle=False,sampler=order,
                      num_workers=3,prefetch_factor=1,pin_memory=True,collate_fn=collate)
def contract():
    code=Path(__file__).parent
    return dict(seed=SEED,batch=BATCH,warm_steps=WARM_STEPS,fine_steps=FINE_STEPS,
                public_initialization_sha256=EXPECTED,cohort_sha256=digest(OUT/'split/cohorts.json'),
                code_sha256={n:digest(code/n) for n in ['run_experiment.py','paper_model.py','metrics.py','prepare_cache.py']},
                variants=dict(rgb='RGB only',early='point-level RGB + LiDAR MLP; masked averaging within patches',
                              spatial='early fusion with two-way local point/patch cross-attention',
                              full='spatial fusion and pose-guided warped history weighted by measured tracks'),
                stages='Identical optimizer-update budget for all cohorts. Frozen encoder warm-up then end-to-end fine tuning, including shared historical encoder in full.',
                validation='All 370 southern work-area frames. Fixed final update. No threshold or checkpoint search. No northern heldout access.',
                metrics='Typed boundary F1 at Euclidean 2 px tolerance on 416 x 320 letterboxed canvas. Threshold 0.5, micro counts per type, simple mean across present types. Unknown excluded.',
                train_settings=dict(optimizer='AdamW',warm_head_lr=.0008,fine_head_lr=.0003,fine_encoder_lr=.00004,
                                    weight_decay=.01,gradient_norm_clip=2.,augmentation='none in the fixed pilot',precision='CUDA mixed FP16'),
                runs=RUNS)
def train_phase(run,head,enc,ids,mode,phase,nsteps,signature):
    end=run/(phase+'_complete.pt')
    if end.exists():
        z=torch.load(end,map_location='cpu');assert z['signature']==signature
        head.load_state_dict(z['head'])
        if enc is not None:enc.load_state_dict(z['encoder'])
        print(run.name,phase,'restored',flush=True)
        return
    head.train()
    if enc is not None:enc.train()
    groups=[{'params':list(head.parameters()),'lr':.0008 if phase=='warm' else .0003}]
    if enc is not None: groups.append({'params':list(enc.parameters()),'lr':.00004})
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler(init_scale=64.)
    base_lr=[g['lr'] for g in opt.param_groups]
    parameters=[p for g in opt.param_groups for p in g['params']]
    planned=schedule(len(ids),nsteps,phase)
    restart=run/(phase+'_resume.pt');first=0
    if restart.is_file():
        state=torch.load(restart,map_location='cpu');assert state['signature']==signature
        head.load_state_dict(state['head'])
        if enc is not None:enc.load_state_dict(state['encoder'])
        opt.load_state_dict(state['opt']);scaler.load_state_dict(state['scaler'])
        first=state['step'];torch.cuda.set_rng_state_all(state['cuda_rng'])
        torch.set_rng_state(state['cpu_rng'])
    batches=loader(ids,phase,mode,planned[first*BATCH:])
    times=time.monotonic();window=[];skips=0
    for step,raw in enumerate(batches,first+1):
        data=device(raw);opt.zero_grad(set_to_none=True)
        plateau=min(1.,step/12.)*(.15+.85*(1.+math.cos(math.pi*(step-1)/max(nsteps-1,1)))/2)
        for group,lr in zip(opt.param_groups,base_lr):group['lr']=lr*plateau
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            output=forward(head,enc,data,phase)
            loss=losses(output,data)
        value=float(loss.detach())
        if not np.isfinite(value):raise FloatingPointError((run.name,phase,step,value))
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(parameters,2.)
        previous_scale=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()<previous_scale:skips+=1
        if skips>max(3,nsteps//20):raise FloatingPointError((run.name,phase,'too many skipped gradient updates',skips))
        window.append(value)
        if step%32==0 or step==nsteps:
            stat=dict(run=run.name,phase=phase,step=step,total=nsteps,mean_loss=float(np.mean(window)),
                      seconds_per_step=(time.monotonic()-times)/(step-first),skipped_updates=skips)
            write(run/'status.json',stat)
            with (run/'progress.jsonl').open('a') as f:f.write(json.dumps(stat)+'\n')
            print(stat,flush=True);window=[]
        if step%128==0 and step<nsteps:
            atomic_pt(restart,dict(signature=signature,step=step,head=head.state_dict(),encoder=enc.state_dict() if enc is not None else None,
                                   opt=opt.state_dict(),scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    atomic_pt(end,dict(signature=signature,head=head.state_dict(),encoder=enc.state_dict() if enc is not None else None,
                       mode=mode,steps=nsteps))
    if restart.exists():restart.unlink()
def evaluate(run,head,enc,ids,mode):
    head.eval();enc.eval();cm=np.zeros((4,4),np.int64);counts=np.zeros((3,4),np.int64);frames=[]
    with torch.inference_mode():
        for batch in loader(ids,'fine',mode):
            data=device(batch)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                sem,edge,_=forward(head,enc,data,'fine')
            shape=batch['sem'].shape[-2:]
            pred=resize(sem,shape).argmax(1).byte().cpu().numpy()
            edges=(resize(edge,shape)>=0).cpu().numpy()
            for sid,y,t,p,e in zip(batch['id'],batch['sem'].numpy(),batch['edge'].numpy(),pred,edges):
                m,b=frame_counts(y,t,p,e);cm+=m;counts+=b
                frames.append(dict(sample_id=sid,confusion=m.tolist(),boundary=b.tolist()))
    write(run/'validation_frames.json',frames)
    return summary(cm,counts)
def run_all():
    metric_selfcheck();RESULTS.mkdir(exist_ok=True); cfg=contract()
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    write(OUT/'protocol.json',cfg)
    cohorts=json.loads((OUT/'split/cohorts.json').read_text())
    val=cohorts['validation'];held=set(cohorts['heldout'])
    assert not held.intersection(val)
    for mode,level in RUNS:
        ids=cohorts['train_levels'][level]
        assert not set(ids)&(held|set(val)) and len(ids)==len(set(ids))
        run=RESULTS/(mode+'__'+level);run.mkdir(exist_ok=True)
        res=run/'metrics.json'
        if res.exists():
            assert json.loads(res.read_text())['signature']==signature
            continue
        fix_seed()
        start=time.monotonic()
        head=DenseModel(mode).cuda()
        train_phase(run,head,None,ids,mode,'warm',WARM_STEPS,signature)
        enc=encoder().cuda()
        train_phase(run,head,enc,ids,mode,'fine',FINE_STEPS,signature)
        scores=evaluate(run,head,enc,val,mode)
        scores.update(run=run.name,mode=mode,level=level,signature=signature,train=len(ids),
                      validation=len(val),heldout_evaluated=False,wall_s=time.monotonic()-start)
        write(res,scores);write(run/'status.json',{'complete':True,'validation':scores})
        print('RESULT',json.dumps(scores,ensure_ascii=False),flush=True)
        del head,enc;torch.cuda.empty_cache()
    print('ALL EXPERIMENTS COMPLETE',flush=True)
if __name__=='__main__':run_all()
