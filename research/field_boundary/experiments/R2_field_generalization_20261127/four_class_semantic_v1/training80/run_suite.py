"""Sequential, restartable training queue on the AutoHar GPU."""
import fcntl
import os
import subprocess
import sys
import time
from files import OUT, PROTOCOL, contract, digest, read, run_folder, save_json, utc

def main():
    p, _ = contract()
    jobs = [(method,seed) for seed in p['training']['seeds'] for method in p['design']['main_comparison']]
    start = utc()
    statepath = OUT/'suite_state.json'
    if statepath.exists():
        old = read(statepath)
        if old['protocol_sha256'] != digest(PROTOCOL):
            raise RuntimeError('Queue belongs to a different training protocol.')
        start = old['started_at']
    def state(phase,completed,**extra):
        save_json(statepath,dict(phase=phase,completed=completed,total=len(jobs),jobs=jobs,
                  started_at=start,utc=utc(),pid=os.getpid(),protocol_sha256=digest(PROTOCOL),**extra))
    for i,(method,seed) in enumerate(jobs):
        folder = run_folder(method,seed); folder.mkdir(parents=True,exist_ok=True)
        done = folder/'complete.json'
        if done.is_file():
            m = read(done)
            assert m['signature']['protocol'] == digest(PROTOCOL) and m['epochs'] == p['training']['epochs']
            continue
        for attempt in range(1,4):
            state('running',i,method=method,seed=seed,attempt=attempt)
            print(utc(),'run',i+1,len(jobs),method,seed,'attempt',attempt,flush=True)
            with (folder/'training.log').open('a',buffering=1) as log:
                status = subprocess.run([sys.executable,'-u',str(OUT/'train_semantic.py'),method,str(seed)],
                                        stdout=log,stderr=subprocess.STDOUT).returncode
            if status == 0 and done.is_file():
                break
            state('retrying' if attempt<3 else 'failed',i,method=method,seed=seed,attempt=attempt,exit_code=status)
            if attempt == 3:
                raise RuntimeError((method,seed,status,'see training.log'))
            time.sleep(15)
    state('testing',len(jobs))
    try:
        subprocess.run([sys.executable,'-u',str(OUT/'score_north.py')],check=True)
    except Exception:
        state('test_failed',len(jobs))
        raise
    state('complete',len(jobs))

if __name__ == '__main__':
    with (OUT/'.suite.lock').open('a') as lockfile:
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
