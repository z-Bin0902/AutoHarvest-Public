"""Check the sensor budget, shared optimization starting point and learned gate before fitting."""
import numpy as np
import torch
from paths import ARMS, DATASET, OUT, SEEDS, contract, digest, prep_signature, read, run_dir, save_json, signature, utc
from comparison import ComparisonFrames, ComparisonNet

def main():
    p,lock=contract()
    cached=read(OUT/'cache_complete.json')
    assert cached['signature']==prep_signature()
    assert cached['aggregate_sha256']==digest(OUT/'cache_hashes.txt')
    for split,values in cached['splits'].items():
        assert values['frames']==lock['splits'][split]['frames']
        assert values['center_unique']==values['spread_unique']
        assert values['center_slots']==values['spread_slots']
        assert values['spread_occupied_subcells']>=values['center_occupied_subcells']
    seed=SEEDS[0]
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    refs={}
    for s in SEEDS:
        for arm in ARMS:
            sig=signature(s,arm)
            assert sig['baseline']==read(run_dir('attention',s)/'complete.json')['signature']
        refs[str(s)]=read(run_dir('attention',s)/'complete.json')['best_sha256']
    frames=ComparisonFrames('validation',seed,p,lock,arm='quality')
    ids=np.array([0,1,2])
    batch=frames.batch(ids)
    center=ComparisonNet('attention',seed,p).cuda().eval()
    quality=ComparisonNet('quality',seed,p).cuda().eval()
    spread=ComparisonNet('spread',seed,p).cuda().eval()
    ref=center.state_dict()
    for name,value in spread.state_dict().items():
        assert torch.equal(value,ref[name])
    for name,value in quality.state_dict().items():
        if '.sparse.weight.' in name:
            assert torch.count_nonzero(value)==0
        else:
            assert torch.equal(value,ref[name.replace('.sparse.original.','.sparse.')])
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        with torch.no_grad():
            original=center(batch)
        y=quality(batch)
        assert torch.equal(original,y)
        loss=torch.nn.functional.cross_entropy(y,batch['sem'].long(),ignore_index=255)
    loss.backward()
    grad=quality.current.decoder.sparse.weight.weight.grad
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad)>0
    after=ComparisonFrames('validation',seed,p,lock,arm='spread')
    assert np.array_equal(frames.length,after.length) and np.array_equal(frames.labels,after.labels)
    b=after.batch(ids)
    for k in ('rgb','sem','history_keys','history_delta','history_logits'):
        assert torch.equal(batch[k],b[k])
    assert torch.equal((batch['patch_to_point']>=0).sum(-1),(b['patch_to_point']>=0).sum(-1))
    with torch.inference_mode(), torch.autocast(device_type='cuda',dtype=torch.float16):
        z=spread(b)
        assert z.shape==original.shape and torch.isfinite(z).all()
    output=dict(utc=utc(),expected=dict(train=1333,validation=370,test=160),
                graph_budgets=cached['splits'],gate_initial_logits_identical=True,gate_gradient=grad.detach().cpu().tolist(),
                base_hashes=refs,cache=cached['aggregate_sha256'],protocol=digest(OUT/'protocol.json'))
    save_json(OUT/'preflight.json',output)
    print('Preflight passed',flush=True)

if __name__=='__main__':
    main()
