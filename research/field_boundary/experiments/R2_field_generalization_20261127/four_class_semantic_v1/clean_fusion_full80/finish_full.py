"""Finish this experiment after its six training jobs, retaining logs across SSH disconnects."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_bytes())

def main():
    while True:
        state=read(HERE/"queue_state.json")
        if state["phase"]=="all_training_complete":break
        if state["phase"]=="stopped":raise RuntimeError(state)
        time.sleep(15)
    for script,log in [("score_full.py","score.log"),("report_full.py","report.log")]:
        with (HERE/log).open("a") as out:
            subprocess.run([sys.executable,"-u",str(HERE/script)],cwd=HERE,stdout=out,stderr=subprocess.STDOUT,check=True)
    assert read(HERE/"交付核验.json")["steps_total"]==80160
    print("已完成整网重训、两区评分、配对表与分割视频。",flush=True)

if __name__=="__main__":
    with (HERE/".finish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
