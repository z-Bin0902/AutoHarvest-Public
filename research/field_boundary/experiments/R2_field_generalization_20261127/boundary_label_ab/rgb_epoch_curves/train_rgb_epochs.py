"""Paired full-epoch RGB learning curves, using the existing model and released labels."""
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from epoch_validation import ROOT, BASE, SouthernValidation, check_masked_loss, fit
from common import OUT, digest, load, write

SEED=2411
EPOCHS=40
ARMS=('old','restored')
NORM_CLIP=2.
HEAD_LR=3e-4
ENCODER_LR=4e-5
cv2.setNumThreads(1)


def freeze_protocol(ids, panel):
    original=load(BASE/'protocol.json')
    for name,value in original['code_sha256'].items():
        assert digest(BASE/'code'/name)==value
    p=dict(seed=SEED,epochs=EPOCHS,batch_size=fit.BATCH,train_frames=len(ids),steps_per_epoch=math.ceil(len(ids)/fit.BATCH),
           validation_frames=len(panel.ids),inputs='Single-frame RGB, 416x320, same four-region and three-boundary heads as the pilot.',
           initialization='Fresh copy of the public ADE20K SegFormer-B0 encoder and the same randomly initialized decoder for both arms. Entire network trained from epoch 1.',
           optimizer=dict(name='AdamW',head_lr=HEAD_LR,encoder_lr=ENCODER_LR,weight_decay=.01,clip=NORM_CLIP,
                          mixed_precision='CUDA FP16 with loss scaling',augmentation='none, as in paired pilot',
                          schedule='One-epoch linear LR ramp, then cosine decay to one tenth of base LR by update 6680.'),
           sampling='Every one of 1333 training images exactly once per epoch, including final batch of five; identical shuffle and dropout seed for both arms.',
           arms='Only training boundary targets differ. Image/semantic arrays shared in memory. Old targets from read-only cache, restored targets from checked working masks.',
           validation='36 previously locked southern RGB frames. Common archived semantic labels and AI-reviewed class-specific boundary regions, including confirmed negatives. North never loaded.',
           validation_loss='Same semantic plus 0.7 boundary objective. Semantic and independent boundary supports pooled over all 36 for validation. Training loss is a sample-weighted mean of optimization batch losses.',
           metrics='Classwise pixel precision/recall/BF1 with fixed threshold .5, Euclidean tolerance 2 working pixels, and semantic mean IoU.',
           primary='Fixed epoch 40; no early stopping or threshold sweep. Best validation checkpoint additionally saved by greatest mean of the three BF1 values, earliest on tie, among epochs 1–40.',
           validation_reference=digest(OUT/'south_review/AI独立描线.json'),validation_panel=digest(OUT/'south_review/panel.json'),
           cohorts=digest(BASE/'split/cohorts.json'),restored_mask_manifest=digest(OUT/'train_labels/manifest.jsonl'),
           source_weights=original['public_initialization_sha256'],original_training_modules=original['code_sha256'],
           driver_sha256=digest(Path(__file__)),validation_code_sha256=digest(ROOT/'epoch_validation.py'))
    path=ROOT/'protocol.json'
    if path.exists():assert load(path)==p
    else:write(path,p)
    return digest(path)


class TrainingImages:
    def __init__(self,ids):
        self.ids=ids
        manifest={row['sample_id']:row for row in (json.loads(line) for line in (OUT/'train_labels/manifest.jsonl').read_text().splitlines())}
        assert set(manifest)==set(ids) and len(ids)==len(set(ids))==1333
        shape=(len(ids),320,416)
        images=np.empty(shape+(3,),np.uint8)
        labels=np.empty(shape,np.uint8)
        edges={arm:np.empty(shape,np.uint8) for arm in ARMS}
        def read_one(pos):
            sid=ids[pos]
            with np.load(BASE/'cache_416x320'/(sid+'.npz')) as f:
                images[pos]=f['rgb'];labels[pos]=f['sem'];edges['old'][pos]=f['edge']
            path=OUT/'train_labels/working'/(sid+'.png')
            assert digest(path)==manifest[sid]['working_sha256']
            mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            assert mask is not None and mask.shape==(320,416)
            edges['restored'][pos]=mask
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(read_one,range(len(ids))))
        self.rgb=torch.from_numpy(images).cuda()
        self.semantic=torch.from_numpy(labels).cuda()
        self.edge={arm:torch.from_numpy(v).cuda() for arm,v in edges.items()}
    def batch(self,arm,order):
        return {'rgb':self.rgb.index_select(0,order),'sem':self.semantic.index_select(0,order),
                'edge':self.edge[arm].index_select(0,order)}


def weights_signature(head,encoder):
    h=hashlib.sha256()
    for net in (encoder,head):
        for name,tensor in net.state_dict().items():
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lr_factor(step,per_epoch):
    if step<=per_epoch:return step/per_epoch
    t=(step-per_epoch)/((EPOCHS-1)*per_epoch)
    return .1+.9*(1+math.cos(math.pi*t))/2


class Trial:
    def __init__(self,arm,protocol):
        self.arm=arm;self.protocol=protocol
        self.root=ROOT/arm
        self.root.mkdir(exist_ok=True)
        fit.SEED=SEED;fit.fix_seed()
        self.head=fit.DenseModel('rgb').cuda()
        self.encoder=fit.encoder().cuda()
        self.initial=weights_signature(self.head,self.encoder)
        self.params=list(self.head.parameters())+list(self.encoder.parameters())
        self.opt=torch.optim.AdamW([dict(params=self.head.parameters(),lr=HEAD_LR),
                                   dict(params=self.encoder.parameters(),lr=ENCODER_LR)],weight_decay=.01)
        self.scaler=torch.cuda.amp.GradScaler(init_scale=64.)
        self.history=[]
        path=self.root/'last.pt'
        if path.exists():
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            assert checkpoint['protocol']==protocol and checkpoint['arm']==arm and checkpoint['initial']==self.initial
            self.head.load_state_dict(checkpoint['head']);self.encoder.load_state_dict(checkpoint['encoder'])
            self.opt.load_state_dict(checkpoint['optimizer']);self.scaler.load_state_dict(checkpoint['scaler'])
            self.history=checkpoint['history']
            assert [h['epoch'] for h in self.history]==list(range(checkpoint['epoch']+1))
            self.publish()
    def publish(self):
        write(self.root/'history.json',dict(arm=self.arm,protocol=self.protocol,initial=self.initial,epochs=self.history))
    def initial_evaluation(self,panel):
        if self.history:return
        v,_=panel.evaluate(self.head,self.encoder)
        self.history.append(dict(epoch=0,updates=0,train_loss=None,validation=v))
        self.publish()
    def optimize(self,data,order,epoch):
        self.head.train();self.encoder.train()
        torch.manual_seed(SEED+10000*epoch);torch.cuda.manual_seed_all(SEED+10000*epoch)
        per_epoch=math.ceil(len(order)/fit.BATCH)
        total_loss=0.;retried=0;seen=0
        begin=time.perf_counter()
        for b,start in enumerate(range(0,len(order),fit.BATCH)):
            step=(epoch-1)*per_epoch+b+1
            factor=lr_factor(step,per_epoch)
            for group,lr in zip(self.opt.param_groups,(HEAD_LR,ENCODER_LR)):group['lr']=lr*factor
            batch=data.batch(self.arm,order[start:start+fit.BATCH])
            for attempt in range(5):
                self.opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    output=fit.forward(self.head,self.encoder,batch,'fine')
                    loss=fit.losses(output,batch)
                value=float(loss.detach())
                if not np.isfinite(value):raise FloatingPointError((self.arm,epoch,b,'nonfinite training loss'))
                self.scaler.scale(loss).backward();self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.params,NORM_CLIP)
                prior=self.scaler.get_scale();self.scaler.step(self.opt);self.scaler.update()
                if self.scaler.get_scale()>=prior:break
                retried+=1
            else:raise FloatingPointError((self.arm,epoch,b,'gradient overflow after retries'))
            n=len(batch['sem']);total_loss+=n*value;seen+=n
        assert seen==len(data.ids)==1333
        return dict(epoch=epoch,updates=epoch*per_epoch,seen=seen,epoch_updates=per_epoch,
                    train_loss=total_loss/seen,lr_head_last=self.opt.param_groups[0]['lr'],
                    lr_encoder_last=self.opt.param_groups[1]['lr'],overflow_retries=retried,
                    fit_seconds=time.perf_counter()-begin)
    def finish_epoch(self,record,panel):
        val,frames=panel.evaluate(self.head,self.encoder)
        record['validation']=val
        previous=max([h['validation']['boundary_macro_f1'] for h in self.history if h['epoch']]+[-1.])
        self.history.append(record)
        snapshot=dict(protocol=self.protocol,initial=self.initial,arm=self.arm,epoch=record['epoch'],
                      head=self.head.state_dict(),encoder=self.encoder.state_dict())
        if val['boundary_macro_f1']>previous:
            fit.atomic_pt(self.root/'best_validation.pt',snapshot)
        if record['epoch']==EPOCHS:
            fit.atomic_pt(self.root/'final_weights.pt',snapshot)
            write(self.root/'final_validation_frames.json',frames)
        fit.atomic_pt(self.root/'last.pt',dict(**snapshot,optimizer=self.opt.state_dict(),
                      scaler=self.scaler.state_dict(),history=self.history))
        self.publish()
        print(f"{self.arm} epoch {record['epoch']}/{EPOCHS} loss {record['train_loss']:.4f} "
              f"val_loss {val['loss']['joint']:.4f} mIoU {val['semantic_miou']:.4f} "
              f"BF1 {val['boundary_macro_f1']:.4f} seconds {record['fit_seconds']:.1f}",flush=True)


def main():
    check_masked_loss()
    rec=load(BASE/'split/cohorts.json');ids=rec['train_levels']['all_train']
    assert len(ids)==len(set(ids))==1333 and set(ids).isdisjoint(set(rec['validation'])|set(rec['heldout']))
    panel=SouthernValidation()
    signature=freeze_protocol(ids,panel)
    print('Loading verified training images and label versions',flush=True)
    train=TrainingImages(ids)
    trials=[Trial(arm,signature) for arm in ARMS]
    assert trials[0].initial==trials[1].initial
    for trial in trials:trial.initial_evaluation(panel)
    assert trials[0].history[0]['validation']['boundary_counts']==trials[1].history[0]['validation']['boundary_counts']
    for epoch in range(1,EPOCHS+1):
        ids_epoch=np.random.default_rng(np.random.SeedSequence([SEED,epoch,41])).permutation(len(ids)).astype(np.int64)
        assert np.array_equal(np.sort(ids_epoch),np.arange(len(ids)))
        key=hashlib.sha256(ids_epoch.tobytes()).hexdigest()
        order=torch.from_numpy(ids_epoch).cuda()
        for trial in trials:
            if trial.history[-1]['epoch']>=epoch:
                assert trial.history[epoch]['order_sha256']==key
                continue
            assert trial.history[-1]['epoch']==epoch-1
            record=trial.optimize(train,order,epoch);record['order_sha256']=key
            trial.finish_epoch(record,panel)
    assert all(t.history[-1]['updates']==6680 for t in trials)
    print('Both RGB curves complete',flush=True)


if __name__=='__main__':
    main()
