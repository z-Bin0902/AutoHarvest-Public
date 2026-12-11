"""Check whether the existing RGB training pipeline can fit eight restored training examples."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from common import BASE, OUT, digest, load, write
from paired_rgb import RestoredFrames
sys.path.insert(0, str(BASE/'code'))
import run_experiment as fit


def select_frames():
    manifest=OUT/'train_labels/manifest.jsonl'
    assert digest(manifest)==load(OUT/'train_labels/summary.json')['manifest_sha256']
    rows=[json.loads(line) for line in manifest.read_text().splitlines()]
    cohorts=load(BASE/'split/cohorts.json')
    assert {r['sample_id'] for r in rows}==set(cohorts['train_levels']['all_train'])
    picked=[]
    for index,quota in enumerate((3,3,2)):
        def rank(row):
            key=f'RGB-fitcheck-v1 {index} '+row['sample_id']
            return hashlib.sha256(key.encode()).hexdigest()
        eligible=[r for r in rows if r['added'][index]>=200 and r['sample_id'] not in picked]
        picked.extend(row['sample_id'] for row in sorted(eligible,key=rank)[:quota])
    assert len(picked)==len(set(picked))==fit.BATCH==8
    assert set(picked).isdisjoint(set(cohorts['validation'])|set(cohorts['heldout']))
    return picked


@torch.inference_mode()
def score(head,encoder,ids):
    head.eval();encoder.eval()
    samples=RestoredFrames(ids,'fine','rgb')
    batch=fit.collate([samples[i] for i in range(len(ids))])
    data=fit.device(batch)
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        output=fit.forward(head,encoder,data,'fine')
        loss=fit.losses(output,data)
    shape=batch['sem'].shape[-2:]
    zsem,zedge=(fit.resize(o,shape) for o in output[:2])
    assert torch.isfinite(loss) and torch.isfinite(zsem).all() and torch.isfinite(zedge).all()
    psem=zsem.argmax(1).byte().cpu().numpy();pedge=(zedge>=0).cpu().numpy()
    cm=np.zeros((4,4),np.int64);counts=np.zeros((3,4),np.int64)
    for truth_sem,truth_edge,sem,edge in zip(batch['sem'].numpy(),batch['edge'].numpy(),psem,pedge):
        current_cm,current_counts=fit.frame_counts(truth_sem,truth_edge,sem,edge)
        cm+=current_cm;counts+=current_counts
    assert np.all(counts[:,3]>0)
    stats=fit.summary(cm,counts)
    stats['precision']=[float(pm/p) if p else 0. for pm,p,_,_ in counts]
    stats['recall']=[float(rm/r) for _,_,rm,r in counts]
    stats['joint_loss_eval']=float(loss)
    return stats


def run():
    root=OUT/'training_fit_check'
    root.mkdir(exist_ok=True)
    ids=select_frames();steps=256;seed=2411
    weights=OUT/'runs'/f'{seed}_restored'/'fine_complete.pt'
    sig=digest(weights)
    assert sig==load(weights.parent/'complete.json')['sha256']
    protocol={'question':'Can the unchanged RGB training code fit restored boundaries on images it has already seen?',
              'selection':'Training fold only, hash-ranked per class (3 cut, 3 road, 2 blocked, unique IDs), each with >=200 source-supported additional class pixels at native resolution.',
              'ids':ids,'seed':seed,'start_weights_sha256':sig,'batch_size':8,'extra_end_to_end_updates':steps,
              'optimizer':'Original fine-tuning phase with a fresh optimizer, same loss, rates, scheduler and batch size. One batch is one pass over the eight images.',
              'evaluation':'Score both states on the same eight training targets at threshold 0.5 and disk tolerance 2. Unknown ignored. No validation or holdout images used.',
              'script_sha256':digest(Path(__file__)),'original_driver_sha256':digest(BASE/'code/run_experiment.py'),
              'loss_sha256':digest(BASE/'code/metrics.py')}
    proto=root/'protocol.json'
    if proto.exists():assert load(proto)==protocol
    else:write(proto,protocol)
    result=root/'result.json'
    if result.exists():
        assert load(result)['protocol_sha256']==digest(proto)
        print('Completed check available at',result,flush=True)
        return
    fit.SEED=seed;fit.fix_seed();fit.Frames=RestoredFrames
    head=fit.DenseModel('rgb').cuda();encoder=fit.encoder().cuda()
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    head.load_state_dict(ck['head']);encoder.load_state_dict(ck['encoder'])
    del ck
    before=score(head,encoder,ids)
    print('Starting 8-image fit check',flush=True)
    with TemporaryDirectory(prefix='autohar_rgb_fitcheck_') as name:
        tmp=Path(name)
        fit.train_phase(tmp,head,encoder,ids,'rgb','fine',steps,digest(proto))
        last=load(tmp/'status.json')
        assert last['step']==steps and last['skipped_updates']==0
        after=score(head,encoder,ids)
    assert before['class_support']==after['class_support']
    assert [c[3] for c in before['boundary_counts']]==[c[3] for c in after['boundary_counts']]
    assert digest(weights)==sig
    write(result,{'protocol_sha256':digest(proto),'seed':seed,'training_images':len(ids),'extra_updates':steps,
                  'skipped_updates':last['skipped_updates'],'type_order':['cut','road','blocked'],'before':before,'after':after,
                  'scope':'In-sample diagnostic on source-restored training labels only. The six comparison checkpoints remain unchanged.'})
    print('Saved fit check',flush=True)

if __name__=='__main__':
    run()
