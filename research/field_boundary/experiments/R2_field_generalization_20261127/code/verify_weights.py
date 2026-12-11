"""Load every final checkpoint on the CPU under its declared architecture and verify all tensors."""
import json,warnings
import torch
from geo_inventory import OUT
from area_split import write
from paper_model import DenseModel,encoder

def main():
    warnings.filterwarnings('ignore',category=FutureWarning)
    torch.set_num_threads(2);protocol=json.loads((OUT/'protocol.json').read_text())
    enc=encoder();heads={n:DenseModel(n) for n in protocol['variants']};out={}
    for seed in (2411,7351,9817):
        root=OUT/'runs' if seed==2411 else OUT/'replicates'/str(seed)
        for mode,level in protocol['runs']:
            run=root/(mode+'__'+level);p=torch.load(run/'fine_complete.pt',map_location='cpu',weights_only=True)
            result=json.loads((run/'metrics.json').read_text())
            assert result['signature']==p['signature'] and p['mode']==mode and p['steps']==168
            enc.load_state_dict(p['encoder'],strict=True);heads[mode].load_state_dict(p['head'],strict=True)
            for name in ('encoder','head'):
                assert all(torch.isfinite(t).all().item() for t in p[name].values())
            out[f'{seed}/{mode}__{level}']=dict(signature=p['signature'],steps=p['steps'],
                encoder_tensors=len(p['encoder']),head_tensors=len(p['head']))
    write(OUT/'权重复核.json',dict(loadable=len(out),finite=True,matching_architecture=True,checkpoints=out))
    print('Loaded 24 complete, finite checkpoints into their declared networks.',flush=True)
if __name__=='__main__':main()
