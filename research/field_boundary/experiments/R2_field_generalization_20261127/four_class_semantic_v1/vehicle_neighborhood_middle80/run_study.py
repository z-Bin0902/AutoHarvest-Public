"""Run the three seeds, seal their weights, then score the north split."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from progress import ROOT, SEEDS, publish, stamp, atomic_bytes

def state(phase, error=None):
    info=dict(phase=phase,utc=stamp())
    if error:info["error"]=error
    atomic_bytes(ROOT/"queue_state.json",(json.dumps(info,ensure_ascii=False)+"\n").encode())
    publish()

def stage(label, args, log):
    state(label)
    with log.open("a") as stream:
        process=subprocess.Popen([sys.executable,"-u",*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        while process.poll() is None:
            publish()
            time.sleep(8)
        if process.returncode:
            raise RuntimeError(f"{label} 退出码 {process.returncode}。见 {log.relative_to(ROOT)}")
    publish()

def wait_training(folder,seed):
    with (folder/".train.lock").open("a") as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                state(f"正在跟进已有训练 {seed}")
                time.sleep(12)
            else:
                fcntl.flock(lock,fcntl.LOCK_UN)
                break

def main():
    assert (ROOT/"入网与等价核验.json").is_file()
    for seed in SEEDS:
        folder=ROOT/"runs"/f"seed_{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        wait_training(folder,seed)
        if not (folder/"complete.json").exists():
            stage(f"整网训练 {seed}",["train.py","M",str(seed)],folder/"train.log")
        done=json.loads((folder/"complete.json").read_bytes())
        assert (done["epochs"],done["updates"])==(80,13680)
    stage("锁定三份南区权重",["compare.py","--seal"],ROOT/"score.log")
    stage("准备北区实测邻域",["prepare_points.py","--roles","test"],ROOT/"prepare_north.log")
    stage("按锁定权重评分",["compare.py"],ROOT/"score.log")
    stage("整理曲线、三线表与视频",["deliver_points.py"],ROOT/"deliver.log")
    state("已完成")

if __name__=="__main__":
    with (ROOT/".queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            state("等待恢复",str(exc))
            raise
