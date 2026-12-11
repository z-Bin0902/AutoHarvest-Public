"""Read back all recovered labels, their unchanged originals and the locked panel."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from common import BASE, OUT, RELEASE, SEEDS, load, digest, write

ROOT=OUT/'train_labels'
cv2.setNumThreads(1)


def verify(row):
    sid=row['sample_id']
    source=RELEASE/'samples'/sid
    files={'old_native_sha256':source/'boundary.png','semantic_sha256':source/'semantic.png',
           'native_sha256':ROOT/'native'/(sid+'.png'),'working_sha256':ROOT/'working'/(sid+'.png')}
    assert all(digest(path)==row[key] for key,path in files.items())
    old, sem, updated, compressed=(cv2.imread(str(file),0) for file in files.values())
    assert old.shape==sem.shape==updated.shape==(1240,1624)
    assert compressed.shape==(320,416)
    y,x=np.nonzero(updated!=old)
    v=updated[y,x]
    assert np.all(old[y,x]==255) and np.all(sem[y,x]==255) and np.all(y<row['roi_bottom'])
    assert np.all((v>=1)&(v<=7)) and [int(np.count_nonzero(v & bit)) for bit in (1,2,4)] == row['added']
    with np.load(BASE/'cache_416x320'/(sid+'.npz')) as f:
        original=f['edge']
    layer=np.zeros((320,416),np.uint8)
    # Integer arithmetic provides an independent check on the half-pixel projection.
    wy=1+((2*y+1)*318)//(2*1240)
    wx=((2*x+1)*416)//(2*1624)
    np.bitwise_or.at(layer,(wy,wx),v)
    projected=np.where((layer!=0)&(original==255),0,original) | layer
    assert np.array_equal(projected,compressed)
    return len(y)>0


if __name__=='__main__':
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    ids=[row['sample_id'] for row in rows];cohort=load(BASE/'split/cohorts.json')
    assert ids == cohort['train_levels']['all_train'] and len(set(ids))==len(ids)==1333
    for folder in ('native','working'):
        assert {f.stem for f in (ROOT/folder).glob('*.png') if not f.name.startswith('._')}==set(ids)
    stats=load(ROOT/'summary.json')
    assert digest(ROOT/'manifest.jsonl')==stats['manifest_sha256']
    with ProcessPoolExecutor(max_workers=4) as pool:
        n=sum(pool.map(verify,rows,chunksize=8))
    assert n==stats['changed_frames']
    panel=load(OUT/'south_review/panel.json')['frames']
    assert {r['sample_id'] for r in panel}<=set(cohort['validation'])
    assert set(cohort['heldout']).isdisjoint(set(ids)|{r['sample_id'] for r in panel})
    for row in panel:
        assert digest(RELEASE/'samples'/row['sample_id']/'image.png')==row['rgb_sha256']
    checks={}
    for s in SEEDS:
        for arm in ('old','restored'):
            root=OUT/'runs'/f'{s}_{arm}';done=load(root/'complete.json')
            assert digest(root/'fine_complete.pt')==done['sha256']
            updates=list(map(json.loads,(root/'progress.jsonl').read_text().splitlines()))
            phases={phase:[r for r in updates if r['phase']==phase][-1] for phase in ('warm','fine')}
            assert phases['warm']['step']==336 and phases['fine']['step']==168
            checks[root.name]=dict(sha256=done['sha256'],skipped_updates=sum(r['skipped_updates'] for r in phases.values()),
                                  old_exact_tensor_match=done['old_run_exact_tensor_match'],
                                  old_max_abs_delta=done['old_run_max_abs_delta'])
    write(OUT/'integrity.json',dict(training_frames_checked=len(ids),native_and_work_masks_checked=2*len(ids),
          changed_frames=n,old_supervised_pixels_preserved=True,integer_resampling_exact=True,raw_panel_images_verified=len(panel),
          northern_heldout_disjoint=True,training_runs=checks))
    print('Verified all training masks, raw panel images and six checkpoints.',flush=True)
