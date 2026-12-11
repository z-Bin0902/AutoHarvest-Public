"""Run the nine paired experiments sequentially and publish visible progress."""
import fcntl
import os
import subprocess
import sys
import time
import traceback

from experiment import HERE,METHODS,SEEDS,digest,prepare_dir,read,run_dir,save_json,utc
from dashboard import render


def main():
    path=HERE/'queue_state.json'
    start=read(path)['started'] if path.is_file() else utc()
    def status(phase,**extra):
        save_json(path,dict(phase=phase,started=start,utc=utc(),pid=os.getpid(),**extra))
        render()
    def run_job(args,log):
        with log.open('a',buffering=1) as stream:
            proc=subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=stream,stderr=subprocess.STDOUT)
            while True:
                try:
                    return proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    render()
    prepare_dir()
    try:
        status('preflight')
        if run_job([HERE/'verify_inputs.py'],HERE/'preflight.log'):
            raise RuntimeError('preflight.log')
        jobs=[(m,s) for s in SEEDS for m in METHODS]
        for i,(m,s) in enumerate(jobs):
            folder=run_dir(m,s)
            if (folder/'complete.json').exists():
                done=read(folder/'complete.json')
                assert done['epochs']==80 and done['signature']['code']['protocol.json']==digest(HERE/'protocol.json')
                continue
            for attempt in range(1,4):
                status('training',method=m,seed=s,finished=i,attempt=attempt)
                rc=run_job([HERE/'train_motion.py',m,str(s)],folder/'training.log')
                if rc==0 and (folder/'complete.json').exists():
                    break
                if attempt==3:
                    raise RuntimeError((m,s,rc,'training.log'))
                status('retrying',method=m,seed=s,finished=i,attempt=attempt)
                time.sleep(12)
        status('testing',finished=len(jobs))
        if run_job([HERE/'evaluate_selected.py'],HERE/'evaluation.log'):
            raise RuntimeError('evaluation.log')
        status('complete',finished=len(jobs))
    except BaseException as exc:
        status('failed',error=str(exc))
        traceback.print_exc()
        raise

if __name__=='__main__':
    with (HERE/'.queue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
