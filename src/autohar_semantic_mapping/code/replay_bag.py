"""One command: original full bag at configurable speed, frozen model, persistent map and browser.

No sensor driver, recorder, hardware preflight or live GNSS admission is used.
"""
from bindings import *
from resource_guard import check
from live_view import write_view
from bag_index import TOPICS
from playback_timing import playback_rate
import math
import argparse
import socket
import datetime
import signal
import subprocess
import time
import traceback
import yaml

FULL = Path('/home/router/Data/semantic_mapping_full_20261026T014352Z')


def main():
    parser = argparse.ArgumentParser(description='原始 37 分钟录包：可调倍速新 SegFormer 分割＋语义建图。')
    parser.add_argument('--rate', type=playback_rate, default=1.0, help='回放倍速 0.25–4，默认 1；例如 --rate 2。只改变发布节奏，不改原始时间戳。')
    parser.add_argument('--headless', action='store_true', help='不打开图形窗口')
    parser.add_argument('--start-offset', type=float, default=0., help='从录包起点偏移秒数；默认从头播放')
    parser.add_argument('--duration', type=float, default=None, help='仅用于短段检查；默认播放至原包结束')
    parser.add_argument('--exit-on-finish', action='store_true', help='保存后关闭窗口；默认保留最终地图供查看')
    parser.add_argument('--domain-id', type=int, default=None, help='可选：覆盖本次 ROS 隔离域，允许 0–200；默认使用本版本配置。')
    parser.add_argument('--viewer-port', type=int, default=None, help='可选：覆盖本次本地查看端口。')
    parser.add_argument('--check-only', action='store_true', help='只检查输入、资源、ROS 隔离域和查看端口；不启动回放、推理或建图。')
    args = parser.parse_args()
    defaults=read(ROOT/'config/run.json')
    if args.domain_id is not None:
        if not 0<=args.domain_id<=200:parser.error('本程序的隔离域范围为 0–200。')
        defaults['domain_id']=args.domain_id
    if args.viewer_port is not None:
        if not 1024<=args.viewer_port<=65535:parser.error('查看端口范围为 1024–65535。')
        defaults['viewer_port']=args.viewer_port
    if not math.isfinite(args.start_offset) or args.start_offset < 0 or (args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0)):
        parser.error('偏移必须非负，时长必须为正。')
    if not args.check_only and not args.headless and not os.environ.get('DISPLAY'):
        parser.error('请在 Jetson 图形桌面终端运行；无窗口运行可使用 --headless。')
    check()
    if not read(ROOT/'evidence/engine_validation.json')['passed']:
        raise RuntimeError('TensorRT 数值一致性验收未通过。')
    frozen = read(FULL/'config/run.json')
    bag = Path(frozen['bag'])
    metadata = yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    bag_start = metadata['starting_time']['nanoseconds_since_epoch']
    total_s = metadata['duration']['nanoseconds']/1e9
    if args.start_offset >= total_s:
        parser.error('偏移超出原始录包。')
    before = read(FULL/'evidence/bag_stats_before.json')
    def unchanged():
        return all(all(stat(p)[k]==s[k] for k in ['size','mtime_ns','inode'])
                   for p, s in before.items())
    if not unchanged():
        raise RuntimeError('原始录包属性与已有记录不同，未启动回放。')
    audit = read(FULL/'evidence/split_session_audit.json')
    assert not audit['test_families'] and audit['source_session'] == frozen['source_session']
    protected = read(ROOT/'evidence/protected_before.json')
    for name in ['config.json','preprocessor_config.json','model.safetensors']:
        p = NEW_MODEL/name
        assert sha(p)==protected[str(p)]['sha256']
    # Humble's localhost switch appends a default small SHM transport after XML.
    # The explicit transport profile itself restricts UDP discovery to loopback.
    profile=ROOT/'config/fastdds_local.xml'
    domain=int(defaults['domain_id']);viewer_port=int(defaults['viewer_port'])
    probe=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    try:
        probe.bind(('127.0.0.1',viewer_port))
    except OSError as exc:
        raise RuntimeError(f'查看端口 {viewer_port} 已占用；可用 --viewer-port 指定空闲端口。现有程序未停止。') from exc
    finally:
        probe.close()
    os.environ.update(ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='0',
                      RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
                      FASTRTPS_DEFAULT_PROFILES_FILE=str(profile),
                      FASTDDS_DEFAULT_PROFILES_FILE=str(profile),
                      RMW_FASTRTPS_USE_QOS_FROM_XML='0')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import String
    rclpy.init()
    monitor = Node('original_bag_replay_monitor')
    eof_pub=monitor.create_publisher(String,'/semantic_replay/eof',10)
    clock = [0]; seg_count = [0]; map_count = [0]
    monitor.create_subscription(Clock, '/clock', lambda m: clock.__setitem__(0, m.clock.sec*10**9+m.clock.nanosec),
                                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    monitor.create_subscription(String, '/segformer/status', lambda m: seg_count.__setitem__(0, json.loads(m.data).get('processed',0)), 10)
    monitor.create_subscription(String, '/semantic_mapping/status', lambda m: map_count.__setitem__(0, map_count[0]+int(json.loads(m.data).get('accepted',False))), 10)
    for _ in range(20):
        rclpy.spin_once(monitor, timeout_sec=0.05)
    occupied={t:monitor.count_publishers(t) for t in [*TOPICS.values(), '/segformer/labels',
            '/segformer/boxed_logits', '/semantic_navigation/poses',
            '/semantic_mapping/map', '/semantic_mapping/delta', '/semantic_mapping/status']}
    occupied={t:n for t,n in occupied.items() if n}
    if occupied:
        monitor.destroy_node();rclpy.try_shutdown()
        raise RuntimeError(f'隔离回放域 {domain} 已有发布者：{occupied}。可用 --domain-id 指定空闲域；现有程序未停止。')
    if args.check_only:
        monitor.destroy_node();rclpy.try_shutdown()
        print(json.dumps(dict(check_passed=True,domain_id=domain,viewer_port=viewer_port,
            viewer_url=f'http://127.0.0.1:{viewer_port}',existing_publishers=occupied,
            source_files_unchanged=True,inference_started=False,playback_started=False,
            vehicle_control_started=False),ensure_ascii=False),flush=True)
        return
    tag = datetime.datetime.now(datetime.timezone.utc).strftime('bag_%Y%m%dT%H%M%SZ')
    out = ROOT/'results'/tag
    out.mkdir(parents=True, exist_ok=False)
    write(out/'runtime_manifest.json',dict(
        files={str(p.relative_to(ROOT)):dict(sha256=sha(p),size=p.stat().st_size)
               for d in ['code','config'] for p in (ROOT/d).rglob('*')
               if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts},
        transport=dict(profile=str(profile),sha256=sha(profile),domain=domain,
                       udp_interfaces=['127.0.0.1'],shm_segment_bytes=268435456,
                       max_message_bytes=8388608,port_queue_capacity=4096)))
    manifest = out/'empty_manifest.jsonl';manifest.write_text('')
    cfg = defaults
    cfg.update(source_mode='original_bag_replay', bag=str(bag), session=frozen['source_session'],
               start_ns=bag_start, end_ns=2**63-1, messages=str(manifest),
               timestamp_index=frozen['timestamp_index'], roi_bottom=frozen['roi_bottom'],
               component='full_session', split='train+val; demonstration only',
               source_scope='User-selected whole recording; no model tuning or accuracy scoring',
               duration_s=total_s, source_start_offset_s=args.start_offset,
               source_duration_limit_s=args.duration, playback_rate=args.rate)
    cfg['navigation'].update(geodetic_origin=frozen['origin'], origin_mode='configured',
                             frame_id='harvest_enu_images1', camera_roi_bottom=cfg['roi_bottom'])
    write(out/'replay_config.json', cfg)
    write(out/'source_scope.json', audit)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               ROS_LOG_DIR=str(out/'ros_logs'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env.pop('CUDA_VISIBLE_DEVICES', None)
    children=[]; logs=[]; resources=[]; viewer=None; player=None; error=None; completed=False; last_guard=[0.]
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    def spawn(command, label):
        log=(out/(label+'.log')).open('w');logs.append(log)
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((label,p));return p
    def poll():
        if time.monotonic()-last_guard[0]>5:
            check();last_guard[0]=time.monotonic()
        rclpy.spin_once(monitor,timeout_sec=0.02)
    def ready(role, process):
        deadline=time.monotonic()+120
        while not (out/(role+'_ready.json')).exists():
            if process.poll() is not None:
                raise RuntimeError(role+' 启动失败，查看 '+str(out/(role+'.log')))
            if time.monotonic()>deadline:raise RuntimeError(role+' 启动超时')
            poll();time.sleep(.1)
    def stop(process, seconds=180):
        if process is None or process.poll() is not None:return
        os.killpg(process.pid,signal.SIGINT)
        try:process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=15)
    print(f'隔离域 {domain}；查看地址 http://127.0.0.1:{viewer_port}',flush=True)
    print('原始录包：'+str(bag),flush=True)
    print(f'录包全长 {total_s:.3f} 秒；目标 {args.rate:g} 倍速；从 {args.start_offset:.3f} 秒开始。',flush=True)
    if args.rate>1:
        print('倍速不等于推理加速：分割和地图仍按各自处理上限运行，忙时取最新图像帧；导航积压时自动降低实际回放速度。',flush=True)
    print('结果：'+str(out),flush=True)
    print('正在加载新 SegFormer。原包开头约 27 秒没有相机图像；不需要连接现场设备。',flush=True)
    try:
        roles={}
        for role in ['nav','map','seg']:
            cmd=[cfg['runtime'],str(ROOT/'code/replay_role.py'),'--role',role,
                 '--config',str(out/'replay_config.json'),'--output',str(out)]
            roles[role]=spawn(cmd,role);ready(role,roles[role])
        viewer=spawn([cfg['runtime'],str(ROOT/'code/replay_role.py'),'--role','view',
                      '--config',str(out/'replay_config.json'),'--output',str(out)],'view')
        ready('view',viewer)
        print('实时查看：http://127.0.0.1:'+str(cfg['viewer_port']),flush=True)
        if not args.headless:
            spawn(['xdg-open','http://127.0.0.1:'+str(cfg['viewer_port'])],'browser')
        command=[cfg['runtime'],str(ROOT/'code/stream_bag.py'),
                 '--config',str(out/'replay_config.json'),'--output',str(out)]
        write(out/'player_command.json',command)
        player=spawn(command,'player');last_print=0;player_started=time.monotonic()
        while player.poll() is None:
            poll()
            if any(p.poll() is not None for p in roles.values()):
                raise RuntimeError('分割或建图消费者退出，查看结果目录日志。')
            if viewer is not None and viewer.poll() is not None:
                if viewer.returncode:raise RuntimeError('显示窗口退出，查看 viewer.log。')
                break
            elapsed=(clock[0]-bag_start)/1e9 if clock[0] else 0
            if args.duration is not None and clock[0] and time.monotonic()-player_started>(args.duration+4)/args.rate+180:
                raise RuntimeError('短段检查未在预期时间内结束，停止本组；查看 player.log 和回放时钟。')
            if time.monotonic()-last_print>=3:
                print(f'原包进度 {elapsed:.1f}/{total_s:.1f} 秒 | 分割 {seg_count[0]} 帧 | 语义更新 {map_count[0]} 次',flush=True)
                resources.append(dict(wall_ns=time.monotonic_ns(),bag_ns=clock[0],segmented=seg_count[0],map_updates=map_count[0]))
                last_print=time.monotonic()
            time.sleep(.005)
        if player.poll() not in [None,0]:raise RuntimeError('录包播放器失败，查看 player.log。')
        playback=read(out/'playback_summary.json') if (out/'playback_summary.json').exists() else {}
        completed=bool(playback.get('all_selected_published')) and args.duration is None and args.start_offset==0
        stop(player)
        if playback.get('all_selected_published'):
            deadline=time.monotonic()+30
            while not (out/'navigation_drained.json').exists():
                eof_pub.publish(String(data=json.dumps(playback['counts'])))
                if time.monotonic()>deadline:raise RuntimeError('定位未接收完原始导航消息，不能宣称完整建图；查看导航统计。')
                poll();time.sleep(.1)
        print('回放已停止，正在保存地图。',flush=True)
        time.sleep(2);stop(roles['seg']);time.sleep(1)
        stop(roles['map']);stop(roles['nav'])
        if any(p.returncode for p in roles.values()):raise RuntimeError('保存阶段消费者退出异常。')
        print('地图已保存：'+str(out/'semantic_map.npz'),flush=True)
        if viewer is not None and not args.exit_on_finish and not args.headless:
            print('可继续查看最终地图；在此终端按 Ctrl+C 退出。',flush=True)
            while viewer.poll() is None:time.sleep(.25)
    except KeyboardInterrupt:
        print('正在停止本次回放并保存地图，请等待。',flush=True)
    except BaseException:
        error=traceback.format_exc();raise
    finally:
        stop(player)
        # Stop segmentation before draining the map, keep navigation alive while it drains.
        for name in ['seg','map','nav','view','browser']:
            for label,p in children:
                if label==name:stop(p)
        for log in logs:log.close()
        monitor.destroy_node();rclpy.try_shutdown()
        write(out/'replay_progress.json',resources)
        write(out/'replay_result.json',dict(full_bag_reached_end=completed,error=error,
              output=str(out),source_bag=str(bag),requested_rate=args.rate,duration_limit_s=args.duration,
              source_start_offset_s=args.start_offset,source_files_unchanged=unchanged(),
              real_sensors_checked=False,sensor_drivers_started=False,vehicle_control_started=False,
              source_headers_unchanged=True,original_receipt_timestamps_from_index=True,
              children=[dict(role=label,pid=p.pid,exit_code=p.returncode) for label,p in children]))


if __name__=='__main__':main()
