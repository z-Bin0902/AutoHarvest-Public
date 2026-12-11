"""Repeat the unchanged fixed protocol under two additional, predeclared seeds."""
import hashlib,json,time
import torch
import run_experiment as exp
from geo_inventory import OUT
from area_split import write

SEEDS=(7351,9817)
def main():
    base=json.loads((OUT/'protocol.json').read_text())
    assert base['seed']==2411
    cohorts=json.loads((OUT/'split/cohorts.json').read_text())
    reserved=set(cohorts['heldout']);val=cohorts['validation']
    assert not set(val)&reserved
    for seed in SEEDS:
        exp.SEED=seed
        cfg=exp.contract()
        comparable=json.loads(json.dumps(cfg))
        assert {k:v for k,v in comparable.items() if k!='seed'}=={k:v for k,v in base.items() if k!='seed'}
        signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        root=OUT/'replicates'/str(seed);root.mkdir(parents=True,exist_ok=True)
        write(root/'protocol.json',cfg)
        for mode,level in exp.RUNS:
            ids=cohorts['train_levels'][level]
            assert not set(ids)&(set(val)|reserved) and len(ids)==len(set(ids))
            run=root/(mode+'__'+level);run.mkdir(exist_ok=True)
            dest=run/'metrics.json'
            if dest.exists():
                assert json.loads(dest.read_text())['signature']==signature
                continue
            exp.fix_seed();t=time.monotonic();head=exp.DenseModel(mode).cuda()
            exp.train_phase(run,head,None,ids,mode,'warm',exp.WARM_STEPS,signature)
            enc=exp.encoder().cuda()
            exp.train_phase(run,head,enc,ids,mode,'fine',exp.FINE_STEPS,signature)
            scores=exp.evaluate(run,head,enc,val,mode)
            scores.update(run=run.name,mode=mode,level=level,signature=signature,train=len(ids),validation=len(val),
                          seed=seed,heldout_evaluated=False,wall_s=time.monotonic()-t)
            write(dest,scores);write(run/'status.json',dict(complete=True,validation=scores))
            print('RESULT',seed,mode,level,flush=True)
            del head,enc;torch.cuda.empty_cache()
    print('ALL REPLICATES COMPLETE',flush=True)
if __name__=='__main__':main()
