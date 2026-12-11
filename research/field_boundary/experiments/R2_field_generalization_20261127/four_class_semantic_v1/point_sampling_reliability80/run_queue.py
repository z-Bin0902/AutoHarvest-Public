"""Durable sequential queue with epoch recovery and a live results page."""
import fcntl
import subprocess
import sys
import time
import traceback
from paths import ARMS, OUT, SEEDS, read, run_dir, save_json, utc
from progress_view import render

def main():
    with (OUT/'.queue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=read(OUT/'queue_state.json')['started'] if (OUT/'queue_state.json').is_file() else utc()
        def status(phase,**extra):
            save_json(OUT/'queue_state.json',dict(started=started,utc=utc(),phase=phase,**extra))
            render()
        def run(args,log):
            with log.open('a',buffering=1) as handle:
                child=subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=handle,stderr=subprocess.STDOUT)
                while True:
                    try:
                        return child.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        render()
        try:
            status('preflight')
            for args in ([OUT/'preflight.py'],[OUT/'geometry_summary.py','validation']):
                if run(args,OUT/'preflight.log'):
                    raise RuntimeError(f'Preparation failed at {args[0].name}')
            jobs=[(arm,seed) for arm in ARMS for seed in SEEDS]
            for i,(arm,seed) in enumerate(jobs):
                folder=run_dir(arm,seed)
                folder.mkdir(parents=True,exist_ok=True)
                for attempt in range(1,4):
                    status('training' if attempt==1 else 'retrying',arm=arm,seed=seed,finished=i,attempt=attempt)
                    rc=run([OUT/'train.py',arm,seed],folder/'training.log')
                    if rc==0 and (folder/'complete.json').is_file():
                        break
                    if attempt==3:
                        raise RuntimeError(f'Training failed in {arm} {seed}; see its training.log')
            status('assessment',finished=len(jobs))
            if run([OUT/'score.py'],OUT/'assessment.log'):
                raise RuntimeError('Scoring failed; see assessment.log')
            if run([OUT/'result_report.py'],OUT/'assessment.log'):
                raise RuntimeError('Result report failed; see assessment.log')
            status('complete',finished=len(jobs))
        except Exception as exc:
            status('failed',error=str(exc))
            traceback.print_exc()
            raise

if __name__=='__main__':
    main()
