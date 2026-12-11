"""Exercise all four input paths, ignored pixels and temporal fallback using development data."""
import json,numpy as np,torch
from geo_inventory import OUT
from paper_model import DenseModel,encoder
from run_experiment import Frames,collate,device,forward,fix_seed
from metrics import losses,metric_selfcheck
def main():
    fix_seed();metric_selfcheck()
    ids=json.loads((OUT/'split/cohorts.json').read_text())['train_levels']['all_train']
    selected=[ids[len(ids)//2],ids[2]]
    enc=encoder().cuda()
    for mode in ['rgb','early','spatial','full']:
        head=DenseModel(mode).cuda();ds=Frames(selected,'warm',mode);data=device(collate([ds[0],ds[1]]))
        with torch.autocast('cuda',dtype=torch.float16):
            out=forward(head,None,data,'warm');loss=losses(out,data)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all().item() for p in head.parameters() if p.grad is not None)
        if mode=='full':
            head.eval()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                data['confidence'].zero_()
                a=forward(head,None,data,'warm')[0]
                data['previous']=data['previous']*0
                b=forward(head,None,data,'warm')[0]
                assert torch.equal(a,b)
            ds=Frames(selected,'fine',mode);data=device(collate([ds[0],ds[1]]));head.train()
            with torch.autocast('cuda',dtype=torch.float16):out=forward(head,enc,data,'fine');loss=losses(out,data)
            loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in enc.parameters())
        print('verified',mode,float(loss.detach()),flush=True)
if __name__=='__main__':main()
