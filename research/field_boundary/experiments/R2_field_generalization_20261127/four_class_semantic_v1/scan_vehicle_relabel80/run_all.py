"""Resume the complete paired training sequence and lock all weights before northern scoring."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from paths import HERE,SEEDS,NAMES,read,save
from live import publish
from config import utc

def stage(name,args,log,poll=False):
    save(HERE/"queue_state.json",dict(phase=name,utc=utc(),command=args))
    publish()
    with log.open("a") as out:
        proc=subprocess.Popen([sys.executable,"-u",*args],cwd=HERE,stdout=out,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if poll:publish()
            time.sleep(4)
        if proc.returncode:
            save(HERE/"queue_state.json",dict(phase="stopped",error=f"{name} exit {proc.returncode}",log=str(log.relative_to(HERE)),utc=utc()))
            publish()
            raise SystemExit(proc.returncode)

def await_existing(folder, name):
    # A replacement supervisor can attach to a live run without touching the GPU process.
    with (folder/".train.lock").open("a") as fp:
        while True:
            try:
                fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                if not (folder/"run.json").exists():
                    time.sleep(2)
                    continue
                save(HERE/"queue_state.json",dict(phase=name,utc=utc(),supervising_existing=True))
                publish()
                time.sleep(6)
                continue
            fcntl.flock(fp,fcntl.LOCK_UN)
            break

def main():
    assert (HERE/"几何输入核验.json").is_file()
    if not (HERE/"训练输入核验.json").is_file():
        stage("input_verification",["preflight.py"],HERE/"preflight.log")
    if not (HERE/"参数配平核验.json").exists():
        stage("融合参数与真实输入核验",["verify_matched.py"],HERE/"matched.log")
    if not (HERE/"实测与补深度范围.json").is_file():
        stage("逐帧深度核验",["coverage.py"],HERE/"coverage.log")
    if not (HERE/"返标实帧几何输入.png").is_file():
        stage("实帧几何图",["input_plot.py"],HERE/"input_plot.log")
    if not (HERE/"三维点云核验.json").is_file():
        stage("三维点云坐标核验",["export_clouds.py"],HERE/"clouds.log")
    for seed in SEEDS:
        for arm,title in NAMES.items():
            folder=HERE/"runs"/arm/f"seed_{seed}"
            folder.mkdir(parents=True,exist_ok=True)
            await_existing(folder,f"{title} {seed}")
            if not (folder/"complete.json").is_file():
                script="fit_middle.py" if arm=="M" else "fit.py"
                stage(f"{title} {seed}",[script,arm,str(seed)],folder/"train.log",True)
            info=read(folder/"complete.json")
            assert info["epochs"]==80 and info["updates"]==13680
    stage("南区选模与北区评分",["score.py"],HERE/"score.log")
    stage("曲线、三线表与视频",["report.py"],HERE/"report.log")
    assert read(HERE/"交付核验.json")["total_updates"]==82080
    save(HERE/"queue_state.json",dict(phase="complete",utc=utc()));publish()
if __name__=="__main__":
    with (HERE/".queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()

