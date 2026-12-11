"""Check split provenance, timestamps, per-pixel exclusivity, and gradient flow."""
from collections import Counter
import numpy as np
import torch
from history_spec import (CLASSES,DS,OUT,SEEDS,contract,digest,folder,manifest,prior,read,save_json)
from history_model import HistoryFrames,HistoryNet,PixelNet

def main():
    p,lock=contract()
    index=read(OUT/'cache_index.json')
    cache=read(OUT/'cache_complete.json')
    assert cache['aggregate_sha256']==digest(OUT/'cache_index.json')
    areas={}
    for role in ('train','validation','test'):
        rows=manifest(role,p,lock)
        areas[role]=set(r['session'] for r in rows)
        for r in rows:
            sid=r['sample_id']
            item=read(OUT/'history_sources'/(sid+'.json'))
            f=OUT/'history_pixels'/(sid+'.npz')
            assert item['session']==r['session'] and item['role']==role
            assert item['sha256']==index[sid]['sha256']==digest(f)
            tc,rc=item['target_ns'],item['receipt_ns']
            scans=item['sources']
            assert len(scans)==len(set((v['shard'],v['message']) for v in scans))
            for s in scans:
                assert (s['message'],s['shard'])!=(item['current_lidar']['message'],item['current_lidar']['shard'])
                assert tc-500000000<=s['first_ns']<=s['last_ns']<tc and s['receipt_ns']<=rc
                assert s['last_ns']<=r['lidar_stamp_ns']
            if item['previous_camera']['available']:
                assert item['previous_camera']['previous_receipt_ns']<=rc and item['previous_camera']['previous_header_ns']<tc
            with np.load(f,allow_pickle=False) as z:
                keys=z['cell']
                age=z['firing_age_us'].astype(np.int64)
                assert item['geometric']==len(keys) and item['kept']==np.sum(z['visual']!=2)
                if len(keys):
                    src=np.array([[s['first_ns'],s['last_ns']] for s in scans],dtype=np.int64)[z['scan_slot']]
                    firing=tc-age*1000
                    assert np.all((firing>=src[:,0]-500)&(firing<=src[:,1]+500))
                    assert np.all((z['support']>=2)&(z['support']<=len(scans))) and np.all(np.isin(z['visual'],[0,1,2]))
                    assert np.all((z['depth']>0)&(z['depth']<=1)) and np.all((keys>=416)&(keys<319*416))
                    assert np.all(np.diff(keys)>0)
                    measured=np.load(prior.raster_path(r),mmap_mode='r').reshape(-1,3)[keys,0]
                    local=np.load(prior.estimate_path(r),mmap_mode='r').ravel()[keys]
                    assert not np.any(measured) and not np.any(local)
    assert not (areas['train']&areas['validation'] or areas['train']&areas['test'] or areas['validation']&areas['test'])
    pilot=read(DS/'depth_motion_check/南区深度核验.json')['records']
    audit=[(r['id'],round(r['corroborated_beyond_local']*318*416),index[r['id']]['geometric']) for r in pilot]
    # The pilot excludes invalid returns before checking the sweep end. Compare the two independently.
    with_history=[k for k,v in index.items() if v['role']=='validation' and v['kept']>0]
    assert with_history
    frames=HistoryFrames('validation','history',p,lock)
    representative=next(i for i,r in enumerate(frames.rows) if r['sample_id'] in with_history)
    data=frames.batch([representative])
    seed=SEEDS[0]
    old=PixelNet('local_fill',seed,p).cuda().eval()
    new=HistoryNet('history',seed,p).cuda().eval()
    assert new.common_initialization()==old.common_initialization()==read(folder('local_fill',seed)/'run.json')['initial_common']
    a=old.backbone.encoder.patch_embeddings[0].proj
    b=new.backbone.encoder.patch_embeddings[0].proj
    assert torch.equal(a.weight,b.weight[:,:8]) and torch.equal(a.bias,b.bias) and not torch.any(b.weight[:,8])
    assert torch.count_nonzero(data['history_depth'])>0
    with torch.no_grad():
        provided={**data,'history_depth':torch.zeros_like(data['history_depth'])}
        torch.backends.cudnn.allow_tf32=False
        x,y=new(data),new(provided)
        assert torch.equal(x,y)
        diff=(old(data)-x).abs().max().item()
        assert diff<5e-4,diff
    loss=torch.nn.functional.cross_entropy(new(data),data['sem'].long(),ignore_index=255)
    loss.backward()
    grad=b.weight.grad[:,8].norm().item()
    assert np.isfinite(grad) and grad>0
    save_json(OUT/'preflight.json',dict(cache=cache['aggregate_sha256'],frames=len(index),pilot_geometry_check=audit,
              pilot_exact=sum(a==b for _,a,b in audit),init_max_logit_diff=diff,seed=seed,example=frames.rows[representative]['sample_id'],
              initial_history_ignored_exactly=True,history_gradient_norm=grad,classes=CLASSES))
    print('all frames verified; pilot agreement',sum(a==b for _,a,b in audit),'of',len(audit),'gradient',grad,flush=True)

if __name__=='__main__':
    main()
