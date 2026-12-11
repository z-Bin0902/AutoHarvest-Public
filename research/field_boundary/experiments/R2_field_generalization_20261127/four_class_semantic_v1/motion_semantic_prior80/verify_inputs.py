"""Verify chronology for all frames and exercise the actual GPU model before training."""
import collections
import json

import numpy as np
import torch

from experiment import HERE,ROOT,SEEDS,contract,digest,manifest,read,save_json,teacher_file,utc
from temporal_model import H,W,TemporalNet


def main():
    protocol,lock=contract()
    audit=HERE/'geometry_audit.jsonl'
    assert digest(audit)==read(HERE/'geometry_complete.json')['audit_sha256']
    metadata=[json.loads(s) for s in audit.read_text().splitlines()]
    assert len({r['sample_id'] for r in metadata})==len(metadata)==1863
    verified={}
    for role in ('train','validation','test'):
        rows=manifest(role,protocol,lock)
        group=[r for r in metadata if r['role']==role]
        assert [r['sample_id'] for r in group]==[r['sample_id'] for r in rows]
        ok=[r for r in group if r['points']]
        for m in ok:
            p,receipt=m['previous_ns'],m['receipt_cutoff_ns']
            assert m['forecast_ns']==p+100_000_000 and p<m['evaluation_target_ns']
            assert max(m['imu_max_header'],m['imu_max_corrected'],m['gnss_max_header'],
                       m['last_return_ns'],m['source_sweep']['stamp_ns'],m['knot_ns'])<=p
            assert max(m['imu_max_receipt'],m['gnss_max_receipt'],m['source_sweep']['receipt_ns'])<=receipt
        verified[role]=dict(frames=len(group),chronology_verified=len(ok),projected_pixels=sum(r['points'] for r in ok))
    seed=SEEDS[0]
    path=teacher_file(seed,'train')
    meta=read(path.with_suffix('.json'))
    assert meta['predictor_code']==digest(HERE/'previous_semantics.py') and digest(path)==meta['sha256']
    rows=manifest('train',protocol,lock)
    available={r['sample_id'] for r in metadata if r['role']=='train' and r['points']>2000}
    i=next(i for i,r in enumerate(rows) if r['sample_id'] in available)
    row=rows[i]
    cache=(ROOT/protocol['data']['working_cache_root']).resolve()
    with np.load(cache/row['cache_file']) as f:
        d={k:torch.from_numpy(f[k]).cuda()[None] for k in ('rgb','point','point_to_patch','patch_to_point','sem')}
    d['rgb']=d['rgb'].float()/255.
    with np.load(HERE/'geometry'/(row['sample_id']+'.npz')) as f:
        ix=np.linspace(0,len(f['keys'])-1,2048,dtype=int)
        d['history_keys']=torch.from_numpy(f['keys'][ix]).cuda()[None]
        d['history_delta']=torch.from_numpy(f['delta'][ix]).cuda()[None]
    d['history_logits']=torch.from_numpy(np.load(path,mmap_mode='r')[i].copy()).cuda()[None]
    support=torch.zeros(H*W,dtype=torch.bool,device='cuda')
    support[d['history_keys'][0].long()]=True
    support=support.view(H,W)
    identity=None
    checks={}
    for method in ('copy','motion','attention'):
        model=TemporalNet(method,seed,protocol).cuda().eval()
        with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.float16):
            out,cur,p,g,keep=model(d,details=True)
            assert torch.equal(out[:,:,~support],cur[:,:,~support])
            assert torch.isfinite(out).all() and torch.allclose(p.sum(-1)[keep],torch.ones_like(g[keep]),atol=1.e-4)
            empty=dict(d,history_keys=torch.full_like(d['history_keys'],-1))
            null,raw,*_=model(empty,details=True)
            assert torch.equal(null,raw)
            same=model(dict(d,history_delta=torch.zeros_like(d['history_delta'])))
            if method=='copy':
                identity=same
            if method=='motion':
                assert torch.allclose(identity,same,rtol=1.e-5,atol=1.e-5)
        if method=='attention':
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                s=model(d)
                loss=torch.nn.functional.cross_entropy(s,d['sem'].long(),ignore_index=255)
            loss.backward()
            norms={name:float(w.grad.norm()) for name,w in model.named_parameters()
                   if name in ('gate.2.weight','query.weight','key.weight','current.decoder.semantic.weight')}
            assert len(norms)==4 and min(norms.values())>0
            checks['nonzero_gradient_norms']=norms
        checks[method]=dict(measured_targets=int(support.sum()),unchanged_outside_support=True,empty_equals_current=True)
    save_json(HERE/'启动核验.json',dict(utc=utc(),coverage=verified,real_train_frame=row['sample_id'],
              zero_motion_matches_copy=True,gpu_checks=checks))
    print('Passed causal cutoffs, identical zero-motion control, no-history equality and real gradients.',flush=True)


if __name__=='__main__':
    main()
