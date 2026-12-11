"""Entire recorded-data software workload: perception, C++ navigation, mission, C8 preview and desktop.
Hardware acquisition is explicitly outside this test; source /clock advances by wall time,
independently of consumer speed. Recorded motion is not command-responsive.
"""
from bindings import *
import argparse,copy,datetime,signal,subprocess,time,shutil,threading
from collections import Counter
import numpy as np
from validate_dual_replay import prepare, summary
from recorded_sensor_outputs import prepare_extra

def run(cfg,out,domain,display):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from std_msgs.msg import String
    from sensor_msgs.msg import PointCloud2,JointState
    from rosgraph_msgs.msg import Clock
    from pkg_can_transceiver_cpp.msg import CanFrame
    from diagnostic_msgs.msg import DiagnosticArray
    from visualization_msgs.msg import MarkerArray
    from load_resources import ResourceSampler
    out.mkdir();cfg=copy.deepcopy(cfg)
    cfg.update(navigation_backend='cpp',realtime_load=True,use_sim_time=False,domain_id=domain)
    cfg['dual_model'].update(enabled=True,rate_hz=1.)
    config=out/'replay_config.json';write(config,cfg);prepare_extra(cfg,out)
    profile=ROOT/'config/fastdds_local.xml'
    env=dict(os.environ,ROS_DOMAIN_ID=str(domain),ROS_LOCALHOST_ONLY='1',AUTOHAR_RECORDED_LOAD='1',
        RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=str(profile),FASTDDS_DEFAULT_PROFILES_FILE=str(profile),
        RMW_FASTRTPS_USE_QOS_FROM_XML='0',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',ROS_LOG_DIR=str(out/'ros_logs'),
        AUTOHAR_GNSS_INSTALLATION=cfg['navigation']['gnss_antenna_installation'],
        DISPLAY=display,XAUTHORITY='/run/user/1000/gdm/Xauthority')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    for key in ['ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION','FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE','RMW_FASTRTPS_USE_QOS_FROM_XML']:
        os.environ[key]=env[key]
    rclpy.init();node=Node('whole_software_load_monitor')
    q=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
    eof=node.create_publisher(String,'/semantic_replay/eof',10)
    clock_pub=node.create_publisher(Clock,'/clock',q)
    children=[];logs=[];clock_origin=None;error=None;states=[];ages=[];resources=[];commands=[];counters=Counter();clock_lags=[]
    def source_now():
        return None if clock_origin is None else clock_origin['record_ns']+time.monotonic_ns()-clock_origin['mono_ns']
    def nav(m):
        d=json.loads(m.data);now=source_now()
        if now is not None and d.get('poses'):
            ages.append(dict(kind='pose',mono_ns=time.monotonic_ns(),age_ms=(now-int(d['poses'][-1][0]))/1e6,
                valid=d.get('navigation_status',{}).get('drive_eligible',False),source_stamp_ns=int(d['poses'][-1][0])))
        counters['pose_messages']+=1
    def map_delta(m):
        now=source_now()
        if now is not None:ages.append(dict(kind='map',mono_ns=time.monotonic_ns(),age_ms=(now-stamp(m))/1e6,source_stamp_ns=stamp(m),points=m.width*m.height))
        counters['map_deltas']+=1
    def state(m):
        d=json.loads(m.data);d['observed_mono_ns']=time.monotonic_ns();states.append(d)
    def command(m):
        commands.append(dict(mono_ns=time.monotonic_ns(),values=list(m.velocity)))
        counters['track_commands']+=1
    def can(m):
        counters['can_preview_frames']+=1
        if m.id==0x18FF0360:
            counters['can_motion_frames']+=int(bool(m.data[0] or m.data[1] or m.data[2] or m.data[3]))
            counters['can_remote_frames']+=int(m.data[4]>=2)
    def markers(m):
        counters['marker_messages']+=1
        counters['nonempty_plan_markers']+=sum(x.ns=='plan' and len(x.points)>=2 for x in m.markers)
    def diagnostics(m):
        for d in m.status:
            if d.name=='c8/control':
                values={v.key:v.value for v in d.values}
                if values.get('dry_run')!='true':raise RuntimeError('Physical CAN detected in isolated load domain')
                counters['c8_diagnostics']+=1
    node.create_subscription(String,'/semantic_navigation/poses',nav,q)
    node.create_subscription(PointCloud2,'/semantic_mapping/delta',map_delta,10)
    node.create_subscription(String,'/walk/status',state,10)
    node.create_subscription(JointState,'/c8_track_controller/commands',command,q)
    node.create_subscription(CanFrame,'/c8/can_tx_preview',can,100)
    node.create_subscription(MarkerArray,'/walk/viz/markers',markers,q)
    node.create_subscription(DiagnosticArray,'/diagnostics',diagnostics,10)
    def spawn(role,args):
        log=(out/(role+'.log')).open('w');logs.append(log)
        p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((role,p));return p
    def spin():
        nonlocal clock_origin
        if clock_origin is None and (out/'player_wall_origin.json').exists():
            clock_origin=read(out/'player_wall_origin.json')
        # Prime simulation time before any recorded sample (rosbag2 waits for its first /clock).
        now=source_now() if clock_origin is not None else cfg['start_ns']
        msg=Clock();msg.clock.sec=now//10**9;msg.clock.nanosec=now%10**9;clock_pub.publish(msg)
        rclpy.spin_once(node,timeout_sec=.005)
    def ready(name,process,timeout=90):
        end=time.monotonic()+timeout
        while not (out/(name+'_ready.json')).exists():
            if process.poll() is not None:raise RuntimeError(name+' exited during startup; see log')
            if time.monotonic()>end:raise RuntimeError(name+' readiness timeout')
            spin()
    for _ in range(20):spin()
    occupied=[t for t in ['/imu/data','/semantic_navigation/poses','/c8_track_controller/commands','/c8/can_tx_preview'] if node.count_publishers(t)]
    if occupied:raise RuntimeError('Domain is occupied: '+str(occupied))
    try:
        for role in ['nav','map','seg']:
            child=spawn(role,[cfg['runtime'],str(ROOT/'code/replay_role.py'),'--role',role,'--config',str(config),'--output',str(out)])
            ready(role,child)
        c8=spawn('c8',['ros2','launch','pkg_harvester_c8_control','c8_control.launch.py','dry_run:=true',
            'config:='+str(WS/'src/pkg_harvester_c8_control/config/c8_autonomy.yaml')])
        walk=spawn('walk',['/usr/bin/python3',str(ROOT/'code/recorded_walk_load.py'),'--output',str(out),
            '--ros-args','-p','use_sim_time:=true','-p','simulated_inputs:=true','-p','auto_start:=true',
            '-p','require_recording:='+str(bool(cfg.get('record_runtime_topics'))).lower(),
            '-p','mission:=whole_field','-p','stop_after_first_corner:=false'])
        ready('walk',walk)
        dashboard=spawn('dashboard',['/usr/bin/python3',str(ROOT/'code/recorded_dashboard_load.py'),'--output',str(out)])
        ready('dashboard',dashboard)
        extra=spawn('auxiliary',[cfg['runtime'],str(ROOT/'code/recorded_sensor_outputs.py'),'--output',str(out)])
        ready('auxiliary',extra)
        # The controller must actually be active, not merely a running launch process.
        end=time.monotonic()+25
        while counters['can_preview_frames']<5 or not node.count_subscribers('/c8_track_controller/commands'):
            if c8.poll() is not None or time.monotonic()>end:raise RuntimeError('C8 dry-run controller did not become active')
            spin()
        if cfg.get('record_runtime_topics'):
            subscribers=node.count_subscribers('/c8/can_tx_preview')
            recorder=spawn('recorder',[str(WS/'install/pkg_harvester_walk_runtime/lib/pkg_harvester_walk_runtime/walk_recording'),'--output',
                str(out/'runtime_recording'),'--include-preview','--use-sim-time','--status-topic','/walk/recording'])
            end=time.monotonic()+25
            while node.count_subscribers('/c8/can_tx_preview')<=subscribers:
                if recorder.poll() is not None or time.monotonic()>end:
                    raise RuntimeError('Passive recorder did not subscribe; see recorder.log')
                spin()
        tegra=shutil.which('tegrastats')
        if tegra:spawn('resources',[tegra,'--interval','1000'])
        player=spawn('player',[cfg['runtime'],str(ROOT/'code/stream_bag.py'),'--config',str(config),'--output',str(out)])
        deadline=time.monotonic()+cfg['duration_s']+150;last_resource=last_report=0
        resource_sampler=ResourceSampler()
        while player.poll() is None:
            for role,p in children:
                if role not in ['player','auxiliary','resources'] and p.poll() is not None:raise RuntimeError(role+' exited during stream')
            if time.monotonic()>deadline:raise RuntimeError('Full-load playback deadline exceeded')
            spin();now=time.monotonic()
            if now-last_resource>=1:
                last_resource=now
                resources.append(resource_sampler.sample(children))
            if now-last_report>=15:
                last_report=now
                print(json.dumps(dict(status='full software load running',counts=dict(counters),
                    last_state={k:states[-1].get(k) for k in ['gate','phase','reason','error']} if states else None)),flush=True)
        if player.returncode:raise RuntimeError('Player failed; see player.log')
        playback=read(out/'playback_summary.json')
        end=time.monotonic()+20
        while not (out/'navigation_drained.json').exists():
            eof.publish(String(data=json.dumps(playback['counts'])));spin()
            if time.monotonic()>end:raise RuntimeError('C++ navigation did not drain')
        end=time.monotonic()+2
        while time.monotonic()<end:spin()
    except BaseException as exc:
        error=str(exc)
    finally:
        # Stop only processes owned by this run, preserving the user's desktop and services.
        for role in ['player','auxiliary','recorder','walk','dashboard','seg','map','nav','c8','resources']:
            for label,p in children:
                if label!=role or p.poll() is not None:continue
                p.send_signal(signal.SIGINT)
                try:p.wait(timeout=40 if role=='recorder' else 20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
                        error=error or role+' required forced cleanup'
        for log in logs:log.close()
        for name,rows in [('walk_states',states),('data_ages',ages),('resources',resources),('commands',commands)]:
            (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        write(out/'full_run_result.json',dict(error=error,counts=dict(counters),children=[dict(role=k,exit_code=p.returncode) for k,p in children],
            hardware_drivers_covered=False,physical_can=False,recorded_trajectory_not_command_responsive=True,
            clock_policy='recorded epoch plus monotonic wall elapsed, independent of player progress'))
        node.destroy_node();rclpy.try_shutdown()
    if error:raise RuntimeError(error)
    result=summary(out);write(out/'metrics.json',result)
    from audit_full_load import audit
    acceptance=audit(out, cfg.get('replay_expectation', 'full'))
    print('FULL_LOAD_RESULT '+json.dumps(result),flush=True)
    print('FULL_LOAD_ACCEPTANCE '+json.dumps(acceptance['checks']),flush=True)
    if not acceptance['scenario']['accepted']:
        raise RuntimeError('Replay expectation or command/delivery contract failed; see acceptance.json')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,default=Path('/media/router/recording2/Lidar_Camera_Data/20261013T010131Z_field_all_unlimited'))
    p.add_argument('--offset',type=float,default=5400);p.add_argument('--duration',type=float,default=180)
    p.add_argument('--domain',type=int,default=196);p.add_argument('--display',default=':1')
    p.add_argument('--expect', choices=['full','motion','stationary'], default='full')
    p.add_argument('--record',action='store_true',help='Include passive sensor/control recording and storage I/O')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not 190<=args.domain<=199:raise ValueError('Full load uses a private 190..199 domain')
    if args.session.name[:8]<'20261012':raise ValueError('Use recordings after October 11')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg,raw=prepare(args.session.resolve(),args.offset,args.duration,out,max_duration=600)
    cfg['record_runtime_topics']=args.record
    cfg['replay_expectation']=args.expect
    cfg['source_scope']='Complete software workload on a bounded original harvest segment'
    print('OUTPUT '+str(out),flush=True)
    try:run(cfg,out/'run',args.domain,args.display)
    finally:
        write(out/'source_integrity.json',dict(source_files_unchanged=all(stat(path)==s for path,s in raw.items()),raw_before=raw))
if __name__=='__main__':main()
