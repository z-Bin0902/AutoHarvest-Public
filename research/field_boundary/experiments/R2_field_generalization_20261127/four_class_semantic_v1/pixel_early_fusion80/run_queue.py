"""Durable serial queue for six full runs, the locked comparison, and report."""
import fcntl
import os
import subprocess
import sys
import time

from pixel_spec import ARMS, OUT, SEEDS, SPEC, digest, folder, read, save_json, utc
from progress import publish

def main():
    statepath=OUT/'queue_state.json'
    old=read(statepath) if statepath.exists() else {}
    checksum=digest(SPEC)
    assert not old or old['protocol']==checksum
    started=old.get('started',utc())
    jobs=[(m,s) for s in SEEDS for m in ARMS]
    def state(phase,finished,**kwargs):
        save_json(statepath,dict(started=started,utc=utc(),protocol=checksum,phase=phase,
                                 finished=finished,total=len(jobs),pid=os.getpid(),**kwargs))
        publish()
    state('starting',0)
    stage='preflight'; finished=0
    try:
        assert read(OUT/'preflight.json')['cache']==read(OUT/'cache_complete.json')['aggregate_sha256']
        for arm,seed in jobs:
            stage=f'{arm}/{seed}'
            path=folder(arm,seed)
            path.mkdir(parents=True,exist_ok=True)
            for attempt in range(1,4):
                state('training',finished,method=arm,seed=seed,attempt=attempt)
                with (path/'training.log').open('a',buffering=1) as log:
                    proc=subprocess.Popen([sys.executable,'-u',str(OUT/'train.py'),arm,str(seed)],
                                          cwd=OUT,stdout=log,stderr=subprocess.STDOUT)
                    while True:
                        try:
                            code=proc.wait(timeout=20)
                            break
                        except subprocess.TimeoutExpired:
                            state('training',finished,method=arm,seed=seed,attempt=attempt)
                if code==0:
                    break
                print(utc(),stage,'exit',code,'attempt',attempt,flush=True)
                if attempt==3:
                    raise RuntimeError(f'{stage} exited {code}')
                time.sleep(8)
            c=read(path/'complete.json')
            assert c['epochs']==80 and c['updates']==13360 and digest(path/'best_validation.pt')==c['best_sha256']
            finished+=1
            print(utc(),stage,'complete',c['best_epoch'],c['best_miou'],flush=True)
        state('scoring',finished)
        for filename, logname in [('assess.py','评分记录.txt'),('report.py','报告生成记录.txt')]:
            stage=filename
            with (OUT/logname).open('a',buffering=1) as log:
                subprocess.run([sys.executable,'-u',str(OUT/filename)],cwd=OUT,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        state('complete',finished)
        print(utc(),'Complete',flush=True)
    except Exception as err:
        state('failed',finished,stage=stage,error=str(err))
        raise

if __name__=='__main__':
    with (OUT/'.queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
