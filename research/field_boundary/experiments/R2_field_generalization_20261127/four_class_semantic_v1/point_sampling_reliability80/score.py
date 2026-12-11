"""Lock all checkpoints first, then score the prespecified regions at fixed resolution."""
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from paths import ARMS, DATASET, OUT, PRIOR, SEEDS, contract, digest, read, run_dir, save_json, utc
from comparison import ComparisonFrames, ComparisonNet
from evaluate_selected import edge_band, group_matrix
from geometry_summary import compute as geometry
from illustration import SAMPLE
from train_semantic import weighted_sum

REGIONS=('whole','boundary','strong','weak','zero','partial','full','history_boundary',
         'crop_stubble','field_road','field_impassable')
TITLES={'whole':'整图','boundary':'全部交界','strong':'局部 RGB 变化最强的交界','weak':'局部 RGB 变化最弱的交界',
        'zero':'所在格无当前回波的交界','partial':'所在格有 1 至 15 个回波的交界','full':'所在格有 16 个回波的交界',
        'history_boundary':'有历史投影的交界','crop_stubble':'未收割作物与已收区交界',
        'field_road':'作物或已收区与道路交界','field_impassable':'作物或已收区与不可通行区交界'}

def lock_weights():
    models=[]
    for seed in SEEDS:
        baseline=read(run_dir('attention',seed)/'history.json')['epochs']
        paired=[(r['order_sha256'],r['augmentation_sha256']) for r in baseline]
        for arm in ('attention',*ARMS):
            folder=run_dir(arm,seed)
            done=read(folder/'complete.json')
            trace=read(folder/'history.json')['epochs']
            assert [r['epoch'] for r in trace]==list(range(1,81))
            assert done['epochs']==80 and done['updates']==trace[-1]['updates']==13360
            assert all(r['train_frames']==1333 and r['validation']['frames']==370 for r in trace)
            assert [(r['order_sha256'],r['augmentation_sha256']) for r in trace]==paired
            top=max(trace,key=lambda r:r['validation']['miou'])
            assert top['epoch']==done['best_epoch'] and top['validation']['miou']==done['best_miou']
            weight=folder/'best_validation.pt'
            assert digest(weight)==done['best_sha256'] and digest(folder/'final_weights.pt')==done['final_sha256']
            with (folder/'steps.csv').open(newline='') as fh:
                rows=csv.DictReader(fh)
                n=0
                for n,r in enumerate(rows,1):
                    assert int(r['update'])==n
                assert n==13360
            models.append(dict(arm=arm,seed=seed,epoch=top['epoch'],file=str(weight.relative_to(DATASET)),
                               sha256=done['best_sha256'],val_miou=done['best_miou']))
    dest=OUT/'weights_locked.json'
    data=dict(models=models,protocol=digest(OUT/'protocol.json'),score_code=digest(Path(__file__)),splits=digest(DATASET/'split_lock.json'))
    if dest.exists():
        old=read(dest);assert all(old[k]==v for k,v in data.items())
    else:
        save_json(dest,dict(**data,utc=utc()))
    return models

def pair_band(y, pairs):
    edge=np.zeros(y.shape,bool)
    for a,b in pairs:
        x,z=y[:,:-1],y[:,1:]
        hit=((x==a)&(z==b))|((x==b)&(z==a))
        edge[:,:-1]|=hit;edge[:,1:]|=hit
        x,z=y[:-1],y[1:]
        hit=((x==a)&(z==b))|((x==b)&(z==a))
        edge[:-1]|=hit;edge[1:]|=hit
    if not edge.any():
        return edge
    return (y<4)&(cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=5.)

def make_regions(frames):
    bits=[]
    for start in range(0,frames.size,16):
        end=min(frames.size,start+16)
        rgb=frames.tensors['rgb'][start:end].cpu().numpy()
        num=(frames.tensors['patch_to_point'][start:end]>=0).sum(-1).cpu().numpy()
        hist=frames.history_keys[start:end].cpu().numpy()
        for j in range(end-start):
            y=frames.labels[start+j]
            band=edge_band(y)
            flags=(y<4).astype(np.uint16)
            flags[band]|=2
            idx=np.flatnonzero(band);take=len(idx)//4
            if take:
                image=rgb[j,1:-1].astype(np.float32)/255.
                dx=cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3)
                dy=cv2.Sobel(image,cv2.CV_32F,0,1,ksize=3)
                power=np.pad(cv2.blur((dx*dx+dy*dy).sum(-1),(7,7)),((1,1),(0,0)),mode='edge')
                rank=idx[np.argsort(power.ravel()[idx],kind='stable')]
                flags.ravel()[rank[-take:]]|=4; flags.ravel()[rank[:take]]|=8
            count=num[j].reshape(20,26).repeat(16,0).repeat(16,1)
            flags[band&(count==0)]|=16
            flags[band&(count>0)&(count<16)]|=32
            flags[band&(count==16)]|=64
            hk=hist[j];hk=hk[hk>=0]
            flags.ravel()[hk[band.ravel()[hk]]]|=128
            for k,pairs in enumerate((((0,2),),((0,1),(2,1)),((0,3),(2,3)))):
                region=pair_band(y,pairs)
                assert not (region&~band).any()
                flags[region]|=1<<(8+k)
            bits.append(flags)
    return np.stack(bits)

@torch.inference_mode()
def score(item,frames,masks,protocol):
    arm=item['arm']
    model=ComparisonNet(arm,item['seed'],protocol)
    ck=torch.load(DATASET/item['file'],map_location='cpu',weights_only=True)
    assert ck['epoch']==item['epoch'] and ck['seed']==item['seed']
    model.load_state_dict(ck['model']);model.cuda().eval()
    weight=torch.tensor(protocol['objective']['class_weights'],device='cuda',dtype=torch.float32)
    cm=np.zeros((len(REGIONS),4,4),np.int64)
    sessions={};gates={};nll=0.
    for start in range(0,frames.size,8):
        ids=np.arange(start,min(start+8,frames.size));batch=frames.batch(ids)
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            logits=model(batch)
            nll+=float(weighted_sum(logits,batch['sem'],weight))
            if arm=='quality':
                features=batch['quality']
                g=model.current.decoder.sparse.multiplier(features).squeeze(-1).float()
                nonempty=features[...,0]>0
                assert torch.all(g[~nonempty]==0)
                for name,mask in [('occupied',nonempty),('one_scan',nonempty&(features[...,2]==0)),
                                  ('multiple_scans',features[...,2]>0),('under_16',nonempty&(features[...,0]<1)),('full',features[...,0]==1)]:
                    n,total=gates.get(name,(0,0.));gates[name]=(n+int(mask.sum()),total+float(g[mask].sum(dtype=torch.float64)))
        pred=logits.argmax(1).byte().cpu().numpy()
        codes=frames.labels[ids].astype(np.int16)*4+pred
        for j in range(len(REGIONS)):
            region=masks[ids]&(1<<j)!=0
            cm[j]+=np.bincount(codes[region],minlength=16).reshape(4,4)
        for j,i in enumerate(ids):
            session=frames.rows[i]['session']
            if item['seed']==SEEDS[0] and frames.rows[i]['sample_id']==SAMPLE:
                folder=OUT/'example_predictions';folder.mkdir(exist_ok=True)
                target=folder/(arm+'.npz')
                temp=folder/(arm+'.stage.npz')
                np.savez_compressed(temp,prediction=pred[j],sample_id=SAMPLE,seed=item['seed'],weight_sha256=item['sha256'])
                temp.replace(target)
            mat=np.bincount(codes[j].ravel(),minlength=16)[:16].reshape(4,4)
            if session not in sessions:sessions[session]=np.zeros((4,4),np.int64)
            sessions[session]+=mat
    assert np.array_equal(cm[0].sum(1),frames.counts.sum(0))
    assert np.array_equal(cm[1],cm[4:7].sum(0)) and cm[2].sum()==cm[3].sum()
    assert np.array_equal(cm[0],sum(sessions.values()))
    out=dict(frames=frames.size,loss=nll/frames.class_mass.sum(),regions={k:group_matrix(cm[j]) for j,k in enumerate(REGIONS)},
             sessions={k:group_matrix(v) for k,v in sessions.items()},
             gate={k:dict(cells=n,mean=v/n if n else None) for k,(n,v) in gates.items()})
    return out

def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    p,lock=contract();models=lock_weights()
    geometry('test')
    scores=OUT/'scores';scores.mkdir(exist_ok=True)
    key=digest(OUT/'weights_locked.json')
    complete=[]
    for role in ('validation','test'):
        masks=None
        for seed in SEEDS:
            for item in [m for m in models if m['seed']==seed]:
                arm=item['arm'];dest=scores/f'{arm}_{seed}_{role}.json'
                if dest.is_file():
                    saved=read(dest);assert saved['lock_sha256']==key and saved['weight']==item
                else:
                    frames=ComparisonFrames(role,seed,p,lock,arm=arm)
                    if masks is None:
                        masks=make_regions(frames)
                        sample_order=[r['sample_id'] for r in frames.rows]
                    assert [r['sample_id'] for r in frames.rows]==sample_order
                    res=score(item,frames,masks,p)
                    if role=='validation':
                        hist=read(run_dir(arm,seed)/'history.json')['epochs'][item['epoch']-1]['validation']
                        assert res['regions']['whole']['confusion']==hist['confusion']
                        assert abs(res['loss']-hist['loss'])<1.e-5
                    if arm=='attention':
                        reference=read(PRIOR/'scores'/f'attention_{seed}_{role}.json')['score']['regions']
                        for k,orig in [('whole','whole'),('boundary','boundary5'),('history_boundary','supported_boundary5')]:
                            assert res['regions'][k]['confusion']==reference[orig]['confusion']
                    saved=dict(lock_sha256=key,role=role,weight=item,score=res)
                    save_json(dest,saved);del frames
                complete.append(saved)
                print(role,seed,arm,saved['score']['regions']['whole']['miou'],flush=True)
        for reg in REGIONS:
            supports=[s['score']['regions'][reg]['class_support'] for s in complete if s['role']==role]
            assert all(x==supports[0] for x in supports)
    assert len(complete)==18
    save_json(OUT/'results.json',dict(utc=utc(),weight_lock=key,scores=complete))

if __name__=='__main__':
    main()
