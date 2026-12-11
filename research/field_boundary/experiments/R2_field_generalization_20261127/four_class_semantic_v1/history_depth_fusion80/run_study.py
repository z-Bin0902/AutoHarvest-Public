"""Keep the experiment resumable from data preparation through delivery."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from history_spec import OUT,SEEDS,digest,folder,read,save_json,utc
from live_page import publish

def update(phase,detail):
    save_json(OUT/'queue_state.json',dict(phase=phase,detail=detail,utc=utc()))
    publish(phase,detail)

def run(args,log,phase,detail):
    with (OUT/log).open('a',buffering=1) as f:
        worker=subprocess.Popen([sys.executable,'-u',*args],cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        while True:
            try:
                result=worker.wait(timeout=20)
                if result:
                    raise subprocess.CalledProcessError(result,args)
                return
            except subprocess.TimeoutExpired:
                update(phase,detail)

def main():
    while not (OUT/'cache_complete.json').exists():
        progress=read(OUT/'cache_progress.json')['processed'] if (OUT/'cache_progress.json').exists() else 0
        update('准备历史深度',f'已登记 {progress}/1,863 帧。')
        time.sleep(20)
    update('核对训练输入','逐帧核验时间、来源、独立图层和网络梯度。')
    run(['verify_inputs.py'],'输入核验.log','核对训练输入','逐帧核验时间、来源、独立图层和网络梯度。')
    for i,seed in enumerate(SEEDS):
        ph,detail='训练中',f'种子 {seed}，此前已完成 {i}/3 组。'
        update(ph,detail)
        f=folder('history',seed)
        f.mkdir(parents=True,exist_ok=True)
        run(['fit.py',str(seed)],str(f/'training.log'),ph,detail)
        c=read(f/'complete.json')
        assert c['epochs']==80 and c['updates']==13360 and digest(f/'best_validation.pt')==c['best_sha256']
        print(utc(),'seed',seed,'selected',c['best_epoch'],flush=True)
    update('锁定权重并评分','复算南区和北区，统计各类 IoU、历史深度覆盖和固定权重消融。')
    run(['score_history.py'],'评分.log','锁定权重并评分','保留全部三个种子。')
    run(['deliver.py'],'制图.log','生成报告','绘制曲线和北区测试视频。')
    update('已完成','三组模型均已完成 80 轮，报告和视频已生成。')

if __name__=='__main__':
    with (OUT/'.queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except Exception as err:
            update('需要检查',str(err))
            raise
