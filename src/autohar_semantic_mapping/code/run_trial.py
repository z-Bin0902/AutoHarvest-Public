"""Launch only this benchmark's consumers, replay, measure, drain and stop them."""
from bindings import *
import argparse
import datetime
import signal
import subprocess
import time
import traceback
from resource_guard import check

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True)
    parser.add_argument('--mode',choices=['old','new_seg','new_map','live_adapter'],default='new_map')
    parser.add_argument('--duration',type=float,default=60.);parser.add_argument('--rate',type=float,default=30.)
    args=parser.parse_args();cfg=read(ROOT/'config/run.json');check()
    out=ROOT/'results'/args.name;out.mkdir(parents=True,exist_ok=False)
    map_mode=args.mode in ['new_map','live_adapter']
    if args.mode=='live_adapter':
        live=read(ROOT/'config/run.json');empty=out/'empty_manifest.jsonl';empty.write_text('')
        live.update(source_mode='live_topics',messages=str(empty))
        write(out/'live_adapter_config.json',live)
    environment=dict(os.environ,ROS_DOMAIN_ID=str(cfg['domain_id']),ROS_LOCALHOST_ONLY='1',
        RMW_IMPLEMENTATION='rmw_fastrtps_cpp',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        ROS_LOG_DIR=str(out/'ros_logs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    environment.pop('CUDA_VISIBLE_DEVICES',None)
    children=[];logs=[];resource_rows=[]
    def spawn(script,extra):
        suffix=('_'+extra[extra.index('--role')+1]) if '--role' in extra else ''
        log=(out/(script+suffix+'.log')).open('w');logs.append(log)
        proc=subprocess.Popen([cfg['runtime'],str(ROOT/'code'/script),*extra],stdout=log,stderr=subprocess.STDOUT,
            env=environment,start_new_session=True,cwd=str(ROOT))
        children.append(proc);return proc
    def monitor():
        check()
        row=dict(monotonic_ns=time.monotonic_ns(),processes=[])
        for p in children:
            if p.poll() is not None:continue
            try:
                lines=Path(f'/proc/{p.pid}/status').read_text().splitlines()
                values={s.split(':',1)[0]:s.split(':',1)[1].strip() for s in lines}
                row['processes'].append(dict(pid=p.pid,rss_kib=int(values.get('VmRSS','0 kB').split()[0]),
                    peak_rss_kib=int(values.get('VmHWM','0 kB').split()[0])))
            except OSError:pass
        resource_rows.append(row)
    def wait_ready(file,proc):
        deadline=time.monotonic()+90
        while not file.exists():
            if proc.poll() is not None:raise RuntimeError('Consumer exited before ready: '+str(proc.returncode))
            if time.monotonic()>deadline:raise RuntimeError('Consumer startup timeout')
            monitor();time.sleep(.5)
    def stop(proc):
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10)
    error=None
    try:
        if map_mode:
            if args.mode=='live_adapter':
                extra=['--config',str(out/'live_adapter_config.json'),'--output',str(out)]
                navigator=spawn('live_role.py',['--role','nav',*extra]);wait_ready(out/'nav_ready.json',navigator)
                mapper=spawn('live_role.py',['--role','map',*extra]);wait_ready(out/'map_ready.json',mapper)
            else:
                navigator=spawn('navigation_node.py',['--output',str(out)]);wait_ready(out/'navigation_ready.json',navigator)
                mapper=spawn('mapping_node.py',['--output',str(out)]);wait_ready(out/'mapping_ready.json',mapper)
        model=cfg['old_model'] if args.mode=='old' else cfg['new_model']
        script='baseline_node.py' if args.mode=='old' else 'live_role.py' if args.mode=='live_adapter' else 'segmentation_node.py'
        role_args=['--role','seg','--config',str(out/'live_adapter_config.json')] if args.mode=='live_adapter' else []
        seg=spawn(script,[*role_args,'--output',str(out),'--ros-args','-p','model_path:='+model,'-p','device:=cuda',
            '-p','precision:=float32','-p','image_topic:=/camera/image_raw','-p','max_rate_hz:='+str(args.rate),'-p','publish_overlay:=true'])
        wait_ready(out/('seg_ready.json' if args.mode=='live_adapter' else 'segmentation_ready.json'),seg)
        replay=spawn('replay_source.py',['--output',str(out),'--duration',str(args.duration)]+(['--seg-only'] if not map_mode else []))
        deadline=time.monotonic()+args.duration+180
        while replay.poll() is None:
            monitor()
            if seg.poll() is not None or (map_mode and (mapper.poll() is not None or navigator.poll() is not None)):raise RuntimeError('Consumer terminated during replay')
            if time.monotonic()>deadline:raise RuntimeError('Original-rate source exceeded bounded deadline')
            time.sleep(.5)
        if replay.returncode:raise RuntimeError('Replay failed')
        time.sleep(2);stop(seg)
        if map_mode:time.sleep(1);stop(mapper);stop(navigator)
        if seg.returncode or (map_mode and mapper.returncode):raise RuntimeError('Consumer failed at shutdown')
        source=read(out/'playback_summary.json')['counts']
        if map_mode:
            mapping=read(out/'mapping_summary.json');navigation=read(out/'navigation_summary.json')
            assert not mapping['failure'] and not navigation['failure']
            assert navigation['received']=={k:source[k] for k in ['imu','gnss']},'Navigation input lost'
            assert mapping['received']=={k:source[k] for k in ['image','cloud']},'Mapping source input lost'
            assert mapping['accepted']>0,'No neural semantic map updates'
        assert read(out/'segmentation_summary.json')['received']==source['image'],'Segmentation input lost'
    except BaseException:
        error=traceback.format_exc();raise
    finally:
        for p in reversed(children):stop(p)
        for log in logs:log.close()
        write(out/'resource_samples.json',resource_rows)
        write(out/'trial.json',dict(mode=args.mode,duration_s=args.duration,max_rate_hz=args.rate,precision='float32',
            ros_domain_id=cfg['domain_id'],children=[dict(pid=p.pid,exit_code=p.returncode) for p in children],
            error=error,completed=error is None,default_model_changed=False,training_modified=False))
    print(json.dumps(dict(completed=True,output=str(out)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
