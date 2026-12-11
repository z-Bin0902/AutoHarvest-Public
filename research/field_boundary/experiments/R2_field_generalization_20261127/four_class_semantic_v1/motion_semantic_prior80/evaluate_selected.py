"""Lock all epochs before northern scoring. Evaluate the same measured support across arms."""
import collections
import csv
import json
import statistics

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiment import (BASE,HERE,METHODS,NAMES,SEEDS,contract,digest,read,run_dir,save_json,teacher_file,utc)
from files import write_csv
from semantic_model import FourClassNet
from temporal_model import H,W,HistoryFrames,TemporalNet
from train_semantic import metric,weighted_sum

SUBSETS=('whole','supported','boundary5','supported_boundary5','without_support')
LABELS=['未收割作物','道路','已收区','不可通行区']


def edge_band(y):
    edge=np.zeros_like(y,bool)
    hor=(y[:,1:]<4)&(y[:,:-1]<4)&(y[:,1:]!=y[:,:-1])
    ver=(y[1:]<4)&(y[:-1]<4)&(y[1:]!=y[:-1])
    edge[:,1:]|=hor
    edge[:,:-1]|=hor
    edge[1:]|=ver
    edge[:-1]|=ver
    if not edge.any():
        return edge
    return (y<4)&(cv2.distanceTransform((~edge).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=5.)


def group_matrix(cm):
    iou,miou=metric(cm) if cm.sum() else ([None]*4,None)
    return dict(pixels=int(cm.sum()),class_support=cm.sum(1).tolist(),iou=iou,miou=miou,confusion=cm.tolist())


@torch.inference_mode()
def assess(net,frames,temporal,protocol):
    net.eval()
    weights=torch.tensor(protocol['objective']['class_weights'],device='cuda',dtype=torch.float32)
    matrices={key:np.zeros((4,4),np.int64) for key in SUBSETS}
    sessions=collections.defaultdict(lambda:np.zeros((4,4),np.int64))
    counters=collections.Counter()
    nll=0.
    for start in range(0,frames.size,8):
        ids=np.arange(start,min(start+8,frames.size))
        d=frames.batch(ids)
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            if temporal:
                output,current,prior,gate,_=net(d,details=True)
                prior_ids=prior.argmax(-1).byte().cpu().numpy()
                gates=gate.cpu().numpy()
                current_ids=current.argmax(1).byte().cpu().numpy()
            else:
                output=net(d)
            nll+=float(weighted_sum(output,d['sem'],weights))
        pred=output.argmax(1).byte().cpu().numpy()
        target_keys=d['history_keys'].int().cpu().numpy()
        for b,i in enumerate(ids):
            y=frames.labels[i]
            valid=y<4
            keys=target_keys[b]
            kept=keys>=0
            keys=keys[kept]
            sup=np.zeros(y.size,bool)
            sup[keys]=True
            sup=sup.reshape(y.shape)
            band=edge_band(y)
            codes=y.astype(np.int32)*4+pred[b]
            for name,mask in zip(SUBSETS,(valid,sup&valid,band,band&sup,valid&~sup)):
                cm=np.bincount(codes[mask],minlength=16).reshape(4,4)
                matrices[name]+=cm
                if name=='whole':
                    sessions[frames.rows[i]['session']]+=cm
            if temporal:
                use=valid.ravel()[keys]
                target=y.ravel()[keys][use]
                new=pred[b].ravel()[keys][use]
                raw=current_ids[b].ravel()[keys][use]
                past=prior_ids[b][kept][use]
                w=gates[b][kept][use]
                counters.update(dict(supported_labeled=len(target),
                      previous_agrees_with_current=int((past==raw).sum()),
                      previous_correct=int((past==target).sum()),current_correct=int((raw==target).sum()),
                      fused_correct=int((new==target).sum()),fixed=int(((raw!=target)&(new==target)).sum()),
                      spoiled=int(((raw==target)&(new!=target)).sum()),sum_history_weight=float(w.sum(dtype=np.float64))))
                assert np.array_equal(current_ids[b][~sup],pred[b][~sup])
    assert np.array_equal(matrices['whole'].sum(1),frames.counts.sum(0))
    assert np.array_equal(matrices['whole'],matrices['supported']+matrices['without_support'])
    if temporal:
        assert counters['fixed']-counters['spoiled']==counters['fused_correct']-counters['current_correct']
        n=counters['supported_labeled']
        counters['mean_history_weight']=float(counters['sum_history_weight']/n) if n else None
    return dict(frames=frames.size,loss=nll/frames.class_mass.sum(),
                regions={k:group_matrix(v) for k,v in matrices.items()},
                sessions={k:group_matrix(v) for k,v in sessions.items()},matched_pixels=dict(counters))


def checkpoint_lock():
    selections=[]
    for seed in SEEDS:
        origin=read(BASE/'spatial'/f'seed_{seed}'/'history.json')['epochs']
        for method in ('spatial',*METHODS):
            dest=BASE/'spatial'/f'seed_{seed}' if method=='spatial' else run_dir(method,seed)
            done=read(dest/'complete.json')
            trace=read(dest/'history.json')['epochs']
            assert len(trace)==done['epochs']==80 and done['updates']==13360
            assert [(e['order_sha256'],e['augmentation_sha256']) for e in trace]==[
                (e['order_sha256'],e['augmentation_sha256']) for e in origin]
            top=max(trace,key=lambda e:e['validation']['miou'])
            assert top['epoch']==done['best_epoch']
            weights=dest/'best_validation.pt'
            assert digest(weights)==done['best_sha256']
            selections.append(dict(seed=seed,method=method,file=str(weights.relative_to(HERE.parent)),
                                   epoch=done['best_epoch'],sha256=done['best_sha256']))
    path=HERE/'评测权重锁定.json'
    if path.exists():
        assert read(path)['models']==selections
    else:
        save_json(path,dict(utc=utc(),models=selections,geometry=read(HERE/'geometry_complete.json')['audit_sha256']))
    return selections


def summarize(rows):
    lookup={(r['seed'],r['method']):r['scores']['test']['regions'] for r in rows}
    names=dict(spatial='已完成的单帧空间模型',**NAMES)
    catalog=[(m,None) for m in names]+[('motion','copy'),('attention','motion'),('attention','copy'),('attention','spatial')]
    out=[]
    for method,ref in catalog:
        for region in SUBSETS:
            for idx,label in enumerate(['mIoU',*LABELS]):
                def number(seed,m):
                    entry=lookup[(seed,m)][region]
                    return entry['miou'] if idx==0 else entry['iou'][idx-1]
                values=[]
                for seed in SEEDS:
                    value=number(seed,method)
                    base=number(seed,ref) if ref else 0.
                    values.append(None if value is None or base is None else 100*(value-base))
                good=[x for x in values if x is not None]
                out.append(dict(方法=names[method],对照=names.get(ref,''),
                    区域=region,指标=label,单位='百分点' if ref else '%',
                    **{str(s):v for s,v in zip(SEEDS,values)},均值=statistics.mean(good) if good else None,
                    种子间样本标准差=statistics.stdev(good) if len(good)>1 else None))
    write_csv(HERE/'北区配对结果.csv',list(out[0]),out)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    p,lock=contract()
    items=checkpoint_lock()
    answers=[]
    for seed in SEEDS:
        for role in ('validation','test'):
            path=teacher_file(seed,role)
            meta=read(path.with_suffix('.json'))
            assert digest(path)==meta['sha256'] and meta['predictor_code']==digest(HERE/'previous_semantics.py')
        for role in ('validation','test'):
            frames=HistoryFrames(role,seed,p,lock)
            for item in [x for x in items if x['seed']==seed]:
                method=item['method']
                dest=HERE/'scores'/f'{method}_{seed}_{role}.json'
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    saved=read(dest)
                    assert saved['weight_sha256']==item['sha256'] and saved['analysis']==digest(HERE/'evaluate_selected.py')
                    continue
                model=FourClassNet('spatial',seed,p) if method=='spatial' else TemporalNet(method,seed,p)
                ck=torch.load(HERE.parent/item['file'],map_location='cpu',weights_only=True)
                model.load_state_dict(ck['model'])
                model.cuda()
                score=assess(model,frames,method!='spatial',p)
                save_json(dest,dict(weight_sha256=item['sha256'],analysis=digest(HERE/'evaluate_selected.py'),score=score))
                print(role,method,seed,score['regions']['whole']['miou'],flush=True)
                del model,ck
            del frames
        for item in [x for x in items if x['seed']==seed]:
            scores={r:read(HERE/'scores'/f"{item['method']}_{seed}_{r}.json")['score'] for r in ('validation','test')}
            answers.append(dict(**item,scores=scores))
    for role in ('validation','test'):
        for region in SUBSETS:
            supports=[r['scores'][role]['regions'][region]['class_support'] for r in answers]
            assert all(s==supports[0] for s in supports)
    save_json(HERE/'分区评测明细.json',dict(utc=utc(),class_names=LABELS,results=answers))
    summarize(answers)

if __name__=='__main__':
    main()
