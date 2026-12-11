"""Subscribe to an already-running sensor stream. Never start drivers or controls."""
from bindings import *
from resource_guard import check
from pkg_harvester_localization import gnss_installation
import argparse
import datetime
import signal
import subprocess
import time

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--roi-bottom',type=int,choices=[868,1240],required=True)
    parser.add_argument('--domain',type=int,required=True);parser.add_argument('--max-rate',type=float,default=10.)
    parser.add_argument('--view',action='store_true',help='打开原图、分割叠加图及累计语义地图窗口')
    args=parser.parse_args()
    if args.view and not os.environ.get('DISPLAY'):
        raise RuntimeError('请在 Jetson 图形桌面终端运行 --view')
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    check()
    os.environ['ROS_DOMAIN_ID']=str(args.domain);os.environ.setdefault('ROS_LOCALHOST_ONLY','0')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from autohar_data_capture_interfaces.msg import GnssNav
    rclpy.init();listener=Node('semantic_mapping_admission');fix=[]
    def receive(msg):
        if msg.source_time_valid and msg.position_type==4 and msg.satellites_used>0 and msg.heading_flag_raw==4:
            fix.append(msg)
    listener.create_subscription(GnssNav,'/gnss/nav',receive,qos_profile_sensor_data)
    deadline=time.monotonic()+30
    while not fix:
        if listener.count_publishers('/segformer/labels') or listener.count_publishers('/semantic_navigation/poses') or listener.count_publishers('/semantic_mapping/map'):
            raise RuntimeError('Existing segmentation/navigation consumer found; no duplicate consumer started')
        if time.monotonic()>deadline:raise RuntimeError('No valid live GNSS fix within 30 seconds; no GPU consumer started')
        rclpy.spin_once(listener,timeout_sec=.1)
    first=fix[-1];listener.destroy_node();rclpy.try_shutdown()
    cfg=read(ROOT/'config/run.json');tag=datetime.datetime.now(datetime.timezone.utc).strftime('live_%Y%m%dT%H%M%SZ')
    out=ROOT/'results'/tag;out.mkdir(parents=True,exist_ok=False)
    empty=out/'empty_manifest.jsonl';empty.write_text('')
    cfg.update(source_mode='live_topics',session=tag,start_ns=stamp(first),end_ns=2**63-1,
        roi_bottom=args.roi_bottom,messages=str(empty),domain_id=args.domain,max_segmentation_rate_hz=args.max_rate,
        bag_start_ns=stamp(first),video_bounds_m=[-60,-60,60,60])
    cfg['navigation'] = gnss_installation.resolve(cfg['navigation'], 'standard')
    cfg['navigation'].update(geodetic_origin=[first.latitude_deg,first.longitude_deg,first.ellipsoid_height_m],
        origin_mode='configured',camera_roi_bottom=args.roi_bottom,frame_id='harvest_enu_'+tag)
    write(out/'live_config.json',cfg)
    for f in ['config.json','preprocessor_config.json','model.safetensors']:
        p=NEW_MODEL/f;assert sha(p)==read(ROOT/'evidence/protected_before.json')[str(p)]['sha256']
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
        ROS_LOG_DIR=str(out/'ros_logs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env.pop('CUDA_VISIBLE_DEVICES',None);children=[];logs=[];viewer=None
    try:
        for role in ['nav','map','seg','view']:
            log=(out/(role+'.log')).open('w');logs.append(log)
            command=[cfg['runtime'],str(ROOT/'code/live_role.py'),'--role',role,'--config',str(out/'live_config.json'),'--output',str(out)]
            children.append(subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        if args.view:
            log=(out/'viewer.log').open('w');logs.append(log)
            deadline=time.monotonic()+120
            while not (out/'view_ready.json').exists():
                if any(p.poll() is not None for p in children) or time.monotonic()>deadline:raise RuntimeError('Live consumer did not become ready')
                time.sleep(.1)
            viewer=subprocess.Popen(['xdg-open','http://127.0.0.1:'+str(cfg['viewer_port'])],env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
        print('实时分割与建图已启动；持续运行直到 Ctrl+C 或关闭地图窗口。结果：'+str(out),flush=True)
        print('绿色=未收获水稻，蓝色=道路，黄色=已收获区域预测，红色=不可通行；无有效观测保留未知。',flush=True)
        while True:
            check()
            if any(p.poll() is not None for p in children):raise RuntimeError('A live consumer exited; stopping this group only')
            time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:
        # This list contains only processes created above, never existing drivers.
        # Stop segmentation, then drain map while navigation is still available.
        ordered=[children[i] for i in [2,1,0,3] if i<len(children)]
        for p in ([viewer] if viewer is not None else [])+ordered:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
                try:p.wait(timeout=45)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
        for f in logs:f.close()
        write(out/'live_shutdown.json',dict(children=[dict(pid=p.pid,exit_code=p.returncode) for p in children],
            viewer_exit_code=None if viewer is None else viewer.returncode,
            source_drivers_started=False,recorder_started=False,vehicle_commands_published=False))

if __name__=='__main__':main()
