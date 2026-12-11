"""Seal validated checkpoints, then compare four semantic IoUs on identical northern pixels."""
import csv
import gc
from collections import defaultdict
import numpy as np
import torch

from history_spec import OUT,OLD,DS,SEEDS,PROTOCOL,contract,digest,folder,manifest,read,save_json,signature,write_csv
from history_model import HistoryFrames,HistoryNet,PixelNet
from train_semantic import evaluate,metric

MAIN=('local_fill','history')
ZONES=('all','on_kept_pixels','on_vetoed_pixels','on_other_pixels','frames_with_history','frames_without_history')
SENSITIVITY=('history_off','history_no_camera_veto')


def freeze():
    p,lock=contract()
    pairs=[]
    stored=read(OLD/'评测权重锁定.json')['models']
    allowed=signature(digest(PROTOCOL))
    curves=[]
    for seed in SEEDS:
        reference=None
        for method in MAIN:
            path=folder(method,seed)
            meta=read(path/'complete.json')
            hist=read(path/'history.json')['epochs']
            assert len(hist)==80 and meta['updates']==13360 and meta['epochs']==80
            assert [x['epoch'] for x in hist]==list(range(1,81))
            assert [x['updates'] for x in hist]==[167*x for x in range(1,81)]
            assert all(x['train_frames']==1333 and x['validation']['frames']==370 for x in hist)
            draw=(meta['initial_common'],[(x['order_sha256'],x['augmentation_sha256']) for x in hist])
            if reference is not None:
                assert reference==draw
            reference=draw
            winner=max(hist,key=lambda x:x['validation']['miou'])
            assert (winner['epoch'],winner['validation']['miou'])==(meta['best_epoch'],meta['best_miou'])
            assert meta['best_sha256']==digest(path/'best_validation.pt') and meta['final_sha256']==digest(path/'final_weights.pt')
            item=dict(method=method,seed=seed,epoch=meta['best_epoch'],south_miou=meta['best_miou'],
                      weights_sha256=meta['best_sha256'],initial_rgb_sha256=meta['initial_common'])
            if method=='local_fill':
                assert item in stored
            else:
                assert meta['signature']==allowed
            with (path/'steps.csv').open() as f:
                count=0
                for count,line in enumerate(csv.DictReader(f),1):
                    assert int(line['update'])==count
                assert count==13360
            pairs.append(item)
            for row in hist:
                v=row['validation']
                curves.append(dict(method=method,seed=seed,epoch=row['epoch'],updates=row['updates'],
                      train_loss=row['train_loss'],south_loss=v['loss'],south_miou=v['miou'],
                      **{f'south_iou_{i}':u for i,u in enumerate(v['iou'])}))
    seal=dict(protocol=digest(OUT/'protocol.json'),input_cache=read(OUT/'cache_complete.json')['aggregate_sha256'],
              frozen_manifest=lock['manifest_sha256'],baseline_lock_sha256=digest(OLD/'评测权重锁定.json'),models=pairs)
    path=OUT/'评测权重锁定.json'
    if path.exists():
        assert read(path)==seal
    else:
        save_json(path,seal)
    write_csv(OUT/'六组逐轮曲线.csv',list(curves[0]),curves)
    return p,lock,pairs,digest(path)


def pixel_groups(frames):
    zones=np.zeros((frames.size,320,416),np.uint8)
    veto=np.zeros(zones.shape,np.float16)
    for i,r in enumerate(frames.rows):
        with np.load(OUT/'history_pixels'/(r['sample_id']+'.npz'),allow_pickle=False) as pack:
            key,flag,z=pack['cell'],pack['visual'],pack['depth']
            zones[i].ravel()[key]=np.where(flag!=2,1,2)
            veto[i].ravel()[key[flag==2]]=z[flag==2]
    return zones,torch.from_numpy(veto).cuda()


@torch.inference_mode()
def predict(model,frames,method,veto):
    result=[]
    model.eval()
    for lo in range(0,frames.size,8):
        hi=min(lo+8,frames.size)
        batch=frames.batch(np.arange(lo,hi))
        if method=='history_off':
            batch['history_depth']=torch.zeros_like(batch['history_depth'])
        elif method=='history_no_camera_veto':
            batch['history_depth']=batch['history_depth']+veto[lo:hi]
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            result.append(model(batch).argmax(1).byte().cpu().numpy())
    return np.concatenate(result)


def matrices(truths,predictions,zones):
    totals={k:np.zeros((4,4),np.int64) for k in ZONES}
    for truth,pred,zone in zip(truths,predictions,zones):
        usable=truth!=255
        joint=16*zone[usable].astype(np.int32)+4*truth[usable]+pred[usable]
        v=np.bincount(joint,minlength=48).reshape(3,4,4)
        for i,k in enumerate(('on_other_pixels','on_kept_pixels','on_vetoed_pixels')):
            totals[k]+=v[i]
        name='frames_with_history' if (zone==1).any() else 'frames_without_history'
        totals[name]+=v.sum(0)
        totals['all']+=v.sum(0)
    out={}
    for key,cm in totals.items():
        iou,miou=metric(cm) if cm.any() else ([None]*4,None)
        out[key]=dict(labeled_by_class=cm.sum(1).tolist(),iou=iou,miou=miou,confusion=cm.tolist())
    return out


def main():
    p,l,locked,seal=freeze()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    weights=torch.tensor(p['objective']['class_weights'],dtype=torch.float32,device='cuda')
    score_dir=OUT/'scores'
    score_dir.mkdir(exist_ok=True)
    rows=[]; zone_records={}
    for role in ('validation','test'):
        data=HistoryFrames(role,'history',p,l)
        if role=='test':
            zones,veto=pixel_groups(data)
        zone_records[role]={}
        for spec in locked:
            method,seed=spec['method'],spec['seed']
            mod=(HistoryNet('history',seed,p) if method=='history' else PixelNet('local_fill',seed,p)).cuda().eval()
            state=torch.load(folder(method,seed)/'best_validation.pt',map_location='cpu',weights_only=True)
            mod.load_state_dict(state['model'])
            first=state['model']['backbone.encoder.patch_embeddings.0.proj.weight']
            norms=first.float().square().sum((0,2,3)).sqrt().tolist()
            assert all(v>0 for v in norms)
            full=evaluate(mod,data,8,weights)
            if role=='validation':
                assert full['confusion']==read(folder(method,seed)/'complete.json')['best_validated']['confusion']
            if method=='local_fill':
                assert full['confusion']==read(OLD/'scores'/f'{role}_{method}_{seed}.json')['scores']['confusion']
            row=dict(role=role,method=method,seed=seed,selection_epoch=spec['epoch'],frames=full['frames'],
                     miou=full['miou'],**{f'iou_{i}':x for i,x in enumerate(full['iou'])})
            rows.append(row)
            save_json(score_dir/f'{role}_{method}_{seed}.json',dict(locked=seal,kernel_l2=norms,scores=full))
            if role=='test':
                zone_records[role].setdefault(str(seed),{})
                saved={}
                for variant in ((method,*SENSITIVITY) if method=='history' else (method,)):
                    pred=predict(mod,data,variant,veto)
                    zone=matrices(data.labels,pred,zones)
                    if variant==method:
                        assert zone['all']['confusion']==full['confusion']
                        if method=='history':
                            saved['primary']=pred
                        if seed==SEEDS[0]:
                            np.savez_compressed(OUT/(variant+'_north.npz'),sample_id=np.array([r['sample_id'] for r in data.rows]),prediction=pred)
                    elif variant=='history_off':
                        no_history=~(zones==1).any(axis=(1,2))
                        assert np.array_equal(pred[no_history],saved['primary'][no_history])
                    else:
                        no_veto=~(zones==2).any(axis=(1,2))
                        assert np.array_equal(pred[no_veto],saved['primary'][no_veto])
                    zone_records[role][str(seed)][variant]=zone
                del pred,saved
            print(role,method,seed,full['miou'],full['iou'],flush=True)
            del mod,state
        if role=='test':
            del veto,zones
        del data
        gc.collect()
        torch.cuda.empty_cache()
    write_csv(OUT/'南北区逐种子成绩.csv',list(rows[0]),rows)
    save_json(OUT/'北区分区和固定权重对照.json',zone_records['test'])
    save_json(OUT/'scores_complete.json',dict(seal=seal,rows=rows))
    print('all six weights verified',flush=True)

if __name__=='__main__':
    main()
