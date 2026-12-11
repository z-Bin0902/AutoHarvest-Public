"""Score the locked northern work area only after all 18 models have been selected."""
import gc
import math
import statistics
import numpy as np
import torch
from files import OUT, PROTOCOL, contract, digest, read, run_folder, save_json, utc, write_csv
from semantic_data import Frames
from semantic_model import FourClassNet
from train_semantic import evaluate, metric, code_signature

def main():
    p, lock = contract()
    tr = p['training']
    signature = code_signature(digest(PROTOCOL))
    jobs = [(m,s) for m in p['design']['main_comparison'] for s in tr['seeds']]
    selections = []
    paired = {}
    for m,s in jobs:
        f = run_folder(m,s)
        completed = read(f/'complete.json'); h = read(f/'history.json')['epochs']
        assert completed['signature'] == signature
        assert [r['epoch'] for r in h] == list(range(1, tr['epochs']+1))
        assert [r['updates'] for r in h] == [tr['updates_per_epoch']*r['epoch'] for r in h]
        assert all(r['train_frames']==1333 and r['validation']['frames']==370 for r in h)
        winner = max(h,key=lambda r:r['validation']['miou'])
        assert (winner['epoch'],winner['validation']['miou']) == (completed['best_epoch'],completed['best_miou'])
        assert digest(f/'best_validation.pt') == completed['best_sha256']
        paired_record = [completed['initial_common'],[(r['order_sha256'],r['augmentation_sha256']) for r in h]]
        assert paired.setdefault(s,paired_record) == paired_record
        selections.append(dict(method=m,seed=s,epoch=winner['epoch'],sha256=completed['best_sha256']))
    locked = {'protocol':signature['protocol'],'selected':selections,'test_manifest':lock['manifest_sha256']['test.jsonl']}
    lockpath = OUT/'北区选模锁定.json'
    if lockpath.exists():
        assert read(lockpath) == locked
    else:
        save_json(lockpath,locked)
    signature_test = digest(lockpath)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    weights = torch.tensor(p['objective']['class_weights'],dtype=torch.float32,device='cuda')
    result = []
    for method in p['design']['main_comparison']:
        group = [x for x in selections if x['method']==method]
        frames = None
        for spec in group:
            seed = spec['seed']
            f = run_folder(method,seed)
            path = f/'north_test.json'
            if path.exists():
                record = read(path)
                assert record['selection_lock'] == signature_test and record['selection'] == spec
            else:
                if frames is None:
                    frames = Frames('test',method,p,lock)
                model = FourClassNet(method,seed,p).cuda()
                best = torch.load(f/'best_validation.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(best['model'])
                v = evaluate(model,frames,tr['batch_size'],weights)
                record = dict(selection_lock=signature_test,selection=spec,utc=utc(),test=v)
                assert v['frames']==160 and len(v['session_confusion'])==2
                save_json(path,record)
                del model,best
            result.append(record)
        del frames
        gc.collect();torch.cuda.empty_cache()
    rows=[]
    for r in result:
        s,v = r['selection'],r['test']
        rows.append(dict(method=s['method'],seed=s['seed'],selected_epoch=s['epoch'],test_frames=v['frames'],
                         loss=v['loss'],miou=v['miou'],**{f'iou_{i}':x for i,x in enumerate(v['iou'])}))
    write_csv(OUT/'北区各次测试.csv',list(rows[0]),rows)
    pooled = []
    for method in p['design']['main_comparison']:
        rr=[r for r in rows if r['method']==method]
        for key in ['miou','iou_0','iou_1','iou_2','iou_3']:
            vals=[r[key] for r in rr if r[key] is not None]
            pooled.append(dict(method=method,metric=key,seeds=len(vals),mean=statistics.mean(vals) if vals else None,
                               sample_sd=statistics.stdev(vals) if len(vals)>1 else None))
    write_csv(OUT/'北区测试汇总.csv', list(pooled[0]), pooled)
    indexed={(r['method'],r['seed']):r for r in rows}
    changes=[]
    for method,baseline in p['design']['comparisons']:
        delta=[indexed[method,s]['miou']-indexed[baseline,s]['miou'] for s in tr['seeds']]
        changes.append(dict(method=method,baseline=baseline,paired_miou_differences=delta,
                            mean=statistics.mean(delta),sample_sd=statistics.stdev(delta)))
    save_json(OUT/'北区配对比较.json',dict(selection_lock=signature_test,comparisons=changes))

if __name__=='__main__':
    main()
