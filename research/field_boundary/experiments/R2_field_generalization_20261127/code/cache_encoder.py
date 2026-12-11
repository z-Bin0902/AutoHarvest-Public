"""Cache only public frozen encoder activations used by the controlled head warm-up."""
import json, os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from geo_inventory import OUT
from prepare_cache import CACHE
from paper_model import encoder,features,EXPECTED

EMBED=OUT/'encoder_cache_416x320'
class Inputs(Dataset):
    def __init__(self,ids):self.ids=ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,k):
        sid=self.ids[k]
        with np.load(CACHE/(sid+'.npz')) as z:
            return sid,z['rgb'],z['prev']
def main():
    torch.set_num_threads(2)
    cohorts=json.loads((OUT/'split/cohorts.json').read_text())
    ids=cohorts['train_levels']['all_train']+cohorts['validation']
    assert not set(ids)&set(cohorts['heldout'])
    EMBED.mkdir(exist_ok=True)
    ids=[s for s in ids if not (EMBED/(s+'.npz')).exists()]
    net=encoder().cuda().eval()
    loader=DataLoader(Inputs(ids),batch_size=5,num_workers=3,shuffle=False)
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
        seen=0
        for s,current,old in loader:
            all_features=features(net,torch.cat((current,old),0).cuda())
            arrays=[z.half().cpu().numpy() for z in all_features]
            n=len(s)
            for i,sid in enumerate(s):
                target=EMBED/(sid+'.npz');tmp=target.with_suffix('.tmp.npz')
                np.savez(tmp,**{'f'+str(j):a[i] for j,a in enumerate(arrays)},previous=arrays[2][i+n])
                tmp.replace(target)
            seen+=n
            if seen%150==0:print('encoder',seen,'/',len(ids),flush=True)
    (EMBED/'source.json').write_text(json.dumps(dict(public_checkpoint_sha256=EXPECTED,train_and_validation_frames=len(cohorts['train_levels']['all_train'])+len(cohorts['validation']))))
    print('encoder cache ready',flush=True)
if __name__=='__main__':main()
