"""Paired RGB fits. Only the boundary array fetched for training differs between arms."""
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from common import BASE, OUT, SEEDS, load, write, digest
sys.path.insert(0,str(BASE/'code'))
import run_experiment as old

OriginalFrames=old.Frames


class RestoredFrames(OriginalFrames):
    def __getitem__(self,k):
        sample=super().__getitem__(k)
        edge=cv2.imread(str(OUT/'train_labels/working'/(sample['id']+'.png')),0)
        if edge is None or edge.shape!=sample['edge'].shape:raise ValueError(sample['id'])
        sample['edge']=edge
        return sample


def train():
    root=OUT/'runs';root.mkdir(exist_ok=True)
    cfg=load(BASE/'protocol.json')
    for name,sig in cfg['code_sha256'].items():assert digest(BASE/'code'/name)==sig
    cohorts=load(BASE/'split/cohorts.json');train_ids=cohorts['train_levels']['all_train']
    val=load(OUT/'south_review/panel.json')['frames']
    assert set(train_ids).isdisjoint(set(cohorts['validation'])|set(cohorts['heldout']))
    assert all(r['sample_id'] in cohorts['validation'] for r in val)
    recovery=load(OUT/'train_labels/summary.json');assert recovery['training_frames']==len(train_ids)==1333
    assert recovery['manifest_sha256']==digest(OUT/'train_labels/manifest.jsonl')
    protocol={'comparison':'fresh_old_labels_vs_source_restored; same RGB architecture, input, semantic targets, samples, initialization and update budget within seed',
              'seeds':SEEDS,'old_protocol_sha256':digest(BASE/'protocol.json'),'cohorts_sha256':digest(BASE/'split/cohorts.json'),
              'recovery_manifest_sha256':recovery['manifest_sha256'],'locked_southern_panel_sha256':digest(OUT/'south_review/panel.json'),
              'crop_eval':'Primary BF1 at Euclidean 2 working pixels, threshold 0.5, class-specific visually assessed broad fixed grid cells. Sum per-class matched/predicted/reference counts, then average across three paired seeds. Unknown excluded. Whole-area legacy scores are not comparable to this panel.',
              'reference':'Independent RGB-only visual polylines; record reviewer provenance and any human signoff separately. Restrict to previously fixed southern frames. Native RGB coordinate equivalents preserved.',
              'release':'fixed final step, batch 8, 336 frozen encoder updates, 168 end-to-end updates, no search or tuning, northern holdout unopened',
              'driver_sha256':digest(Path(__file__))}
    protocol=json.loads(json.dumps(protocol))
    fp=OUT/'protocol.json'
    if fp.exists():assert load(fp)==protocol
    else:write(fp,protocol)
    for seed in SEEDS:
        for arm in ('old','restored'):
            r=root/f'{seed}_{arm}';r.mkdir(exist_ok=True);done=r/'complete.json'
            sig=hashlib.sha256(json.dumps([protocol,arm,seed],sort_keys=True).encode()).hexdigest()
            if done.exists():
                assert load(done)['signature']==sig and digest(r/'fine_complete.pt')==load(done)['sha256']
                continue
            start=time.monotonic();old.SEED=seed;old.Frames=OriginalFrames if arm=='old' else RestoredFrames
            old.fix_seed()
            head=old.DenseModel('rgb').cuda()
            old.train_phase(r,head,None,train_ids,'rgb','warm',old.WARM_STEPS,sig)
            enc=old.encoder().cuda()
            old.train_phase(r,head,enc,train_ids,'rgb','fine',old.FINE_STEPS,sig)
            saved=torch.load(r/'fine_complete.pt',map_location='cpu',weights_only=True)
            assert saved['signature']==sig and saved['steps']==168
            assert all(torch.isfinite(t).all() for name in ('head','encoder') for t in saved[name].values())
            identical=None;max_delta=None
            if arm=='old':
                previous=(BASE/'runs' if seed==2411 else BASE/'replicates'/str(seed))/'rgb__all_train/fine_complete.pt'
                ref=torch.load(previous,map_location='cpu',weights_only=True)
                max_delta=max(float((saved[k][n].float()-ref[k][n].float()).abs().max()) for k in ('head','encoder') for n in saved[k])
                identical=(max_delta==0.)
            write(done,dict(seed=seed,arm=arm,signature=sig,sha256=digest(r/'fine_complete.pt'),seconds=time.monotonic()-start,
                            old_run_exact_tensor_match=identical,old_run_max_abs_delta=max_delta))
            print('SAVED',seed,arm,flush=True)
            del enc,head,saved;torch.cuda.empty_cache()
    print('ALL SIX RGB FITS COMPLETE',flush=True)
if __name__=='__main__':train()
