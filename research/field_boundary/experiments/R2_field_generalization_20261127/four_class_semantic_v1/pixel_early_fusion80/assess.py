"""Freeze all nine validation selections, then evaluate the paired models on equal pixels."""
import csv
import gc
import os
import statistics
from pathlib import Path
import numpy as np
import torch

from pixel_spec import (ARMS, DATASET, OUT, PROTOCOL, SEEDS, SPEC, contract, digest, estimate_path,
                        folder, manifest, raster_path, read, save_json, signature, utc, write_csv)
from pixel_model import PixelFrames, PixelNet
from semantic_data import Frames
from semantic_model import FourClassNet
from train_semantic import code_signature, evaluate, metric

METHODS=('rgb',*ARMS)
ROLES=('validation','test')
METRICS=('miou','iou_0','iou_1','iou_2','iou_3')
COMPARISONS=(('measured','rgb'),('local_fill','rgb'),('local_fill','measured'))

def freeze():
    protocol, lock = contract()
    old_signature = code_signature(digest(PROTOCOL))
    current_signature=signature(digest(PROTOCOL))
    selections=[]; all_epochs=[]
    for seed in SEEDS:
        shared=None
        for method in METHODS:
            path=folder(method,seed)
            meta=read(path/'complete.json')
            history=read(path/'history.json')['epochs']
            expected_sig=old_signature if method=='rgb' else current_signature
            assert meta['signature']==expected_sig and meta['updates']==13360 and meta['epochs']==80
            assert [h['epoch'] for h in history]==list(range(1,81))
            assert [h['updates'] for h in history]==[167*e for e in range(1,81)]
            assert all(h['train_frames']==1333 and h['validation']['frames']==370 for h in history)
            draws=[(h['order_sha256'],h['augmentation_sha256']) for h in history]
            pair=(meta['initial_common'],draws)
            assert shared is None or pair==shared
            shared=pair
            winner=max(history,key=lambda h:h['validation']['miou'])
            assert (winner['epoch'],winner['validation']['miou'])==(meta['best_epoch'],meta['best_miou'])
            assert meta['best_sha256']==digest(path/'best_validation.pt')
            assert meta['final_sha256']==digest(path/'final_weights.pt')
            with (path/'steps.csv').open() as steps:
                count=0
                for count,row in enumerate(csv.DictReader(steps),1):
                    assert int(row['update'])==count
            assert count==13360
            selections.append({'method':method,'seed':seed,'epoch':meta['best_epoch'],'south_miou':meta['best_miou'],
                               'weights_sha256':meta['best_sha256'],'initial_rgb_sha256':meta['initial_common']})
            for h in history:
                all_epochs.append(dict(method=method,seed=seed,epoch=h['epoch'],updates=h['updates'],training_loss=h['train_loss'],
                    south_loss=h['validation']['loss'],south_miou=h['validation']['miou'],
                    **{f'south_iou_{i}':v for i,v in enumerate(h['validation']['iou'])}))
    seal={'protocol_sha256':digest(SPEC),'split_sha256':digest(DATASET/'split_lock.json'),
          'test_manifest_sha256':lock['manifest_sha256']['test.jsonl'],
          'selection':'highest full southern validation mIoU, earliest tie','models':selections}
    old=OUT/'评测权重锁定.json'
    if old.exists():
        assert read(old)==seal
    else:
        save_json(old,seal)
    write_csv(OUT/'九组逐轮训练指标.csv',list(all_epochs[0]),all_epochs)
    return selections,digest(old),protocol,lock

def evidence_groups(protocol,lock):
    result=[]
    for row in manifest('test',protocol,lock):
        real=np.load(raster_path(row),allow_pickle=False)[:,:,0]>0
        filled=np.load(estimate_path(row),allow_pickle=False)>0
        assert not np.any(real&filled)
        result.append(np.where(real,0,np.where(filled,1,2)).astype(np.uint8))
    return np.stack(result)

@torch.inference_mode()
def check_predictions(model,frames,method,seed,record,groups):
    path=OUT/'北区预测'
    path.mkdir(exist_ok=True)
    outputs=[]
    model.eval()
    for start in range(0,frames.size,8):
        batch=frames.batch(np.arange(start,min(start+8,frames.size)))
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            pred=model(batch).argmax(1).byte().cpu().numpy()
        outputs.append(pred)
    assembled=np.concatenate(outputs)
    assert assembled.shape==(160,320,416)
    matrices=np.zeros((3,4,4),np.int64)
    for truth,pred,group in zip(frames.labels,assembled,groups):
        valid=truth!=255
        joint=group[valid]*16+truth[valid]*4+pred[valid]
        matrices+=np.bincount(joint.astype(np.int64),minlength=48).reshape(3,4,4)
    assert matrices.sum(axis=0).tolist()==record['confusion']
    if seed==SEEDS[0]:
        temp=path/(method+'.part.npz')
        np.savez_compressed(temp,sample_id=np.array([r['sample_id'] for r in frames.rows]),prediction=assembled)
        os.replace(temp,path/(method+'.npz'))
    return matrices

def stats(values):
    return dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values),seeds=list(values))

def main():
    chosen,seal,protocol,lock=freeze()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    weights=torch.tensor(protocol['objective']['class_weights'],dtype=torch.float32,device='cuda')
    scores=OUT/'scores'
    scores.mkdir(exist_ok=True)
    data={}; regional={}
    for role in ROLES:
        groups=evidence_groups(protocol,lock) if role=='test' else None
        for method in METHODS:
            frames=Frames(role,'rgb',protocol,lock) if method=='rgb' else PixelFrames(role,method,protocol,lock)
            for spec in (s for s in chosen if s['method']==method):
                seed=spec['seed']; f=folder(method,seed)
                model=(FourClassNet('rgb',seed,protocol) if method=='rgb' else PixelNet(method,seed,protocol)).cuda()
                selected=torch.load(f/'best_validation.pt',map_location='cpu',weights_only=True)
                assert selected['epoch']==spec['epoch'] and selected['miou']==spec['south_miou']
                first=selected['model']['backbone.encoder.patch_embeddings.0.proj.weight'].float()
                norms=first.square().sum((0,2,3)).sqrt().tolist()
                assert len(norms)==(3 if method=='rgb' else 8)
                if method!='rgb':
                    assert all(v>0 for v in norms[:7]) and (norms[7]>0)==(method=='local_fill')
                model.load_state_dict(selected['model'])
                v=evaluate(model,frames,8,weights)
                if role=='validation':
                    known=read(f/'complete.json')['best_validated']
                    assert v['confusion']==known['confusion'] and abs(known['loss']-v['loss'])<1.e-5
                elif method=='rgb':
                    known=read(f/'north_test.json')['test']
                    assert v['confusion']==known['confusion'] and v['miou']==known['miou']
                assert len(v['session_confusion'])==({'validation':8,'test':2}[role])
                assert np.asarray(v['confusion']).sum(1).tolist()==frames.counts.sum(0).tolist()
                data[role,method,seed]=v
                save_json(scores/f'{role}_{method}_{seed}.json',dict(scope=role,locked=seal,selection=spec,scores=v,
                                                                    input_kernel_l2=norms))
                if role=='test':
                    regional[method,seed]=check_predictions(model,frames,method,seed,v,groups)
                print(role,method,seed,'mIoU',v['miou'],v['iou'],flush=True)
                del model,selected
            del frames
            gc.collect()
            torch.cuda.empty_cache()
    summary={}; rows=[]; individual=[]; pairs=[]
    for role in ROLES:
        table={}
        for m in METHODS:
            table[m]={}
            for s in SEEDS:
                rec=data[role,m,s]
                i=dict(role=role,method=m,seed=s,frames=rec['frames'],loss=rec['loss'],miou=rec['miou'],
                       **{f'iou_{j}':v for j,v in enumerate(rec['iou'])})
                individual.append(i)
            for name in METRICS:
                table[m][name]=stats([r[name] for r in individual if r['role']==role and r['method']==m])
                v=table[m][name]
                rows.append(dict(role=role,method=m,metric=name,mean_percent=100*v['mean'],sd_points=100*v['sample_sd'],
                                 **{f'seed_{seed}_percent':100*x for seed,x in zip(SEEDS,v['seeds'])}))
        delta={}
        for a,b in COMPARISONS:
            key=a+'-'+b
            delta[key]={}
            for name in METRICS:
                values=[100*(x-y) for x,y in zip(table[a][name]['seeds'],table[b][name]['seeds'])]
                d=delta[key][name]=stats(values)
                pairs.append(dict(role=role,comparison=key,metric=name,mean_points=d['mean'],sd_points=d['sample_sd'],
                                  **{f'seed_{s}_points':x for s,x in zip(SEEDS,values)}))
        summary[role]={'scores':table,'paired_points':delta}
    zones={}
    for j,key in enumerate(('measured','estimated','empty')):
        support=regional['rgb',SEEDS[0]][j].sum(1)
        zone_scores={}
        for method in METHODS:
            assert all(np.array_equal(regional[method,s][j].sum(1),support) for s in SEEDS)
            zone_scores[method]=stats([metric(regional[method,s][j])[1] for s in SEEDS])
        zones[key]={'labeled_pixels_by_class':support.tolist(),'miou':zone_scores}
    save_json(OUT/'结果.json',dict(utc=utc(),seal=seal,selected=chosen,scopes=summary,north_evidence_zones=zones))
    for filename,lines in [('南北区各次成绩.csv',individual),('四类分割指标汇总.csv',rows),('同种子配对提升.csv',pairs)]:
        write_csv(OUT/filename,list(lines[0]),lines)
    print('All selected weights replayed, all northern RGB results reproduced.',flush=True)

if __name__=='__main__':
    main()
