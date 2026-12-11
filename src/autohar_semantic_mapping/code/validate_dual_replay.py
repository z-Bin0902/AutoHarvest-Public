"""Short original-data A/B replay. Only perception/navigation/map processes are started."""
from bindings import *
import argparse
from collections import OrderedDict
import copy
import datetime
import signal
import sqlite3
import struct
import subprocess
import time
import yaml
import numpy as np


def prepare(session, offset, duration, out, max_duration=60):
    from bag_index import TOPICS
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from autohar_data_capture_interfaces.msg import GnssNav
    from pkg_harvester_localization.gnss_installation import for_recording, resolve
    bag = session/'rosbag2'
    metadata = yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    bag_start = metadata['starting_time']['nanoseconds_since_epoch']
    start = bag_start + round(offset*1e9)
    end = start + round(duration*1e9)
    if offset < 3 or duration <= 0 or duration > max_duration or end > bag_start+metadata['duration']['nanoseconds']:
        raise ValueError(f'Choose offset >=3 seconds and duration in (0,{max_duration}] within the bag')
    arrays = {k: [] for k in TOPICS}
    raw = {str(bag/'metadata.yaml'): stat(bag/'metadata.yaml')}
    origin = None
    image_shape = None
    for f in metadata['files']:
        begin = f['starting_time']['nanoseconds_since_epoch']
        if begin+f['duration']['nanoseconds'] < start-3_000_000_000 or begin > end+1_000_000_000:
            continue
        path = bag/f['path']; raw[str(path)] = stat(path)
        number = int(path.stem.rsplit('_', 1)[1])
        con = sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)
        try:
            topics = {name: tid for tid, name in con.execute('SELECT id,name FROM topics')}
            for kind, topic in TOPICS.items():
                lo = start-3_000_000_000 if kind in ('imu','gnss') else start
                hi = end+1_000_000_000 if kind in ('imu','gnss') else end
                rows = con.execute('SELECT id,timestamp,substr(data,5,8) FROM messages WHERE topic_id=? AND timestamp BETWEEN ? AND ? ORDER BY timestamp,id',
                                   (topics[topic], lo, hi)).fetchall()
                for mid, record, header in rows:
                    sec, nano = struct.unpack('<iI', header)
                    arrays[kind].append((sec*10**9+nano, record, mid, number))
                    if (kind == 'gnss' and origin is None) or (kind == 'image' and image_shape is None):
                        payload = con.execute('SELECT data FROM messages WHERE id=?', (mid,)).fetchone()[0]
                        if kind == 'gnss':
                            msg = deserialize_message(payload, GnssNav)
                            geo = [msg.latitude_deg, msg.longitude_deg, msg.ellipsoid_height_m]
                            if msg.source_time_valid and msg.position_type == 4 and msg.heading_flag_raw == 4 and np.isfinite(geo).all():
                                origin = geo
                        else:
                            msg = deserialize_message(payload, Image)
                            image_shape = (msg.height, msg.width)
        finally:
            con.close()
    if origin is None or not all(arrays.values()):
        raise RuntimeError('Selected segment lacks usable RTK origin or required sensor topics')
    if image_shape != (1240, 1624):
        raise ValueError('Projection configuration expects 1240 x 1624; recorded shape is '+str(image_shape))
    data = {}
    gaps = {}
    for kind, rows in arrays.items():
        a = np.asarray(sorted(rows, key=lambda r:r[1]), dtype=np.int64)
        prefix = TOPICS[kind].strip('/').replace('/', '_')
        for j, field in enumerate(['header','recorder','id','file']):
            data[prefix+'_'+field] = a[:,j]
        gaps[kind] = float(np.diff(np.sort(a[:,0])).max()/1e6) if len(a)>1 else None
    index = out/'source_timestamp_indexes.npz'
    np.savez_compressed(index, **data)
    cfg = read(WS/'src/pkg_harvester_walk_runtime/config/sensors.json')
    cfg.update(source_mode='original_bag_replay', session=session.name, bag=str(bag),
        start_ns=start-4_000_000_000, end_ns=end+2_000_000_000,
        duration_s=duration, source_start_offset_s=4., source_duration_limit_s=duration,
        timestamp_index=str(index), playback_rate=1., max_segmentation_rate_hz=5.,
        messages=str(out/'empty_manifest.jsonl'), roi_bottom=image_shape[0],
        source_scope='Short unlabelled October 13/12 replay; no accuracy score or training',
        acquisition_date=session.name[:8], split='unlabelled replay; no ground truth',
        refinement_validation=True)
    cfg['navigation'].update(geodetic_origin=origin, origin_mode='configured',
        frame_id='harvest_enu_'+session.name[:8]+'_dual_replay', camera_roi_bottom=image_shape[0])
    cfg['navigation'] = resolve(cfg['navigation'], for_recording(bag_start))
    (out/'empty_manifest.jsonl').write_text('')
    write(out/'source_selection.json', dict(session=str(session), offset_s=offset, duration_s=duration,
        start_recorder_ns=start, end_recorder_ns=end, counts={k:len(v) for k,v in arrays.items()},
        source_max_gap_ms=gaps, image_shape=image_shape, origin=origin,
        antenna_installation=cfg['navigation']['gnss_antenna_installation'],
        raw_before=raw, manual_ground_truth_available=False))
    write(out/'prepared_config.json', cfg)
    return cfg, raw


def summary(out):
    def rows(name):
        return [json.loads(x) for x in (out/name).read_text().splitlines()] if (out/name).exists() else []
    fast = rows('segmentation.jsonl'); slow = rows('refinement.jsonl'); mapping = rows('mapping.jsonl')
    def metrics(items, key):
        a = [x[key] for x in items if key in x]
        return dict(count=len(a), median=float(np.median(a)), p95=float(np.percentile(a,95)), maximum=float(max(a))) if a else {}
    def hz(items):
        t = [r['published_mono_ns'] for r in items if 'published_mono_ns' in r and not r.get('expired')]
        return (len(t)-1)*1e9/(t[-1]-t[0]) if len(t)>1 else 0.
    return dict(fast_frames=len(fast), fast_hz=hz(fast),
        fast_latency_ms=metrics(fast,'receive_to_publish_ms'),
        refinements=sum(not x.get('expired',True) for x in slow), refinement_hz=hz(slow),
        refinement_latency_ms=metrics(slow,'receive_to_publish_ms'),
        unet_ms=metrics(slow,'unet_preprocess_inference_ms'),
        changed_fraction=metrics(slow,'changed_fraction'),
        map_accepted=sum(x['accepted'] for x in mapping),
        map_refined=sum(x.get('accepted') and x.get('segmentation_branch')=='segformer_unet' for x in mapping),
        map_worker_ms=metrics(mapping,'map_worker_ms'))


def run(cfg, out, domain, dual):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from autohar_segformer.images import decode_rgb
    from PIL import Image as PILImage, ImageDraw
    import cv2
    out.mkdir()
    cfg = copy.deepcopy(cfg); cfg['dual_model']['enabled'] = dual; cfg['domain_id'] = domain
    write(out/'replay_config.json', cfg)
    profile = ROOT/'config/fastdds_local.xml'
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1',
        RMW_IMPLEMENTATION='rmw_fastrtps_cpp', FASTRTPS_DEFAULT_PROFILES_FILE=str(profile),
        FASTDDS_DEFAULT_PROFILES_FILE=str(profile), RMW_FASTRTPS_USE_QOS_FROM_XML='0',
        PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', ROS_LOG_DIR=str(out/'ros_logs'),
        AUTOHAR_GNSS_INSTALLATION=cfg['navigation']['gnss_antenna_installation'])
    env.pop('CUDA_VISIBLE_DEVICES', None)
    os.environ.update({k:env[k] for k in ['ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION',
        'FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE','RMW_FASTRTPS_USE_QOS_FROM_XML']})
    rclpy.init()
    monitor = Node('dual_replay_validation')
    eof = monitor.create_publisher(String, '/semantic_replay/eof', 10)
    cameras, scores = OrderedDict(), OrderedDict()
    samples = []; last_example = [-1]
    def cache(target, msg, capacity):
        target[stamp(msg)] = msg
        while len(target)>capacity:target.popitem(last=False)
    def refined(msg):
        t = stamp(msg)
        if t not in cameras or t not in scores or t-last_example[0]<12_000_000_000:
            return
        rgb = decode_rgb(cameras[t]); h,w = rgb.shape[:2]
        scale=min(512/h,512/w); rh,rw=round(h*scale),round(w*scale); top,left=(512-rh)//2,(512-rw)//2
        rgb=cv2.resize(rgb,(541,413),interpolation=cv2.INTER_AREA)
        panels=[rgb]
        labels=[]
        for prediction in [scores[t],msg]:
            a=np.frombuffer(prediction.data,dtype='<f4').reshape(512,512,4)
            label=cv2.resize(a[top:top+rh,left:left+rw],(541,413),interpolation=cv2.INTER_LINEAR).argmax(2)
            labels.append(label)
            panels.append(cv2.addWeighted(rgb,.5,np.array(COLORS,dtype=np.uint8)[label],.5,0))
        sheet=PILImage.new('RGB',(1623,455),'#142030')
        draw=ImageDraw.Draw(sheet)
        for i,(panel,title) in enumerate(zip(panels,['Original RGB','SegFormer (same frame)','SegFormer + U-Net (1 Hz)'])):
            sheet.paste(PILImage.fromarray(panel),(541*i,34));draw.text((541*i+8,8),title,fill='white')
        name=f'comparison_{len(samples)+1:02d}.jpg';sheet.save(out/name,quality=94)
        samples.append(dict(source_stamp_ns=t,file=name,display_disagreement_fraction=float((labels[0]!=labels[1]).mean())))
        last_example[0]=t
    q=QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT)
    monitor.create_subscription(Image,'/camera/image_raw',lambda m:cache(cameras,m,16),q)
    monitor.create_subscription(Image,'/segformer/boxed_logits',lambda m:cache(scores,m,8),q)
    monitor.create_subscription(Image,'/segformer/refined_logits',refined,q)
    for _ in range(10):rclpy.spin_once(monitor,timeout_sec=.05)
    topics=['/camera/image_raw','/iv_points','/semantic_navigation/poses','/segformer/boxed_logits']
    if any(monitor.count_publishers(t) for t in topics):
        monitor.destroy_node();rclpy.try_shutdown()
        raise RuntimeError('Replay domain is occupied; choose another --domain')
    children=[]; logs=[]
    def spawn(label, script, *args):
        log=(out/(label+'.log')).open('w');logs.append(log)
        p=subprocess.Popen([cfg['runtime'],str(ROOT/'code'/script),'--config',str(out/'replay_config.json'),
            '--output',str(out),*args],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((label,p));return p
    def spin():
        rclpy.spin_once(monitor,timeout_sec=.02)
    def stop(p):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGINT)
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
    error=None
    try:
        for role in ['nav','map','seg']:
            p=spawn(role,'replay_role.py','--role',role)
            deadline=time.monotonic()+120
            while not (out/(role+'_ready.json')).exists():
                if p.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(role+' did not become ready; see '+str(out/(role+'.log')))
                spin()
        player=spawn('player','stream_bag.py')
        deadline=time.monotonic()+cfg['duration_s']+120
        last_print=0.
        while player.poll() is None:
            if any(p.poll() is not None for label,p in children if label!='player'):
                raise RuntimeError('Perception consumer exited; inspect role logs')
            if time.monotonic()>deadline:
                raise RuntimeError('Bounded replay deadline exceeded')
            spin()
            if time.monotonic()-last_print>10:
                print(out.name+': original-time replay running',flush=True);last_print=time.monotonic()
        if player.returncode:raise RuntimeError('Player failed; inspect player.log')
        playback=read(out/'playback_summary.json')
        if not playback['all_selected_published']:raise RuntimeError('Selected source messages were not all published')
        deadline=time.monotonic()+30
        while not (out/'navigation_drained.json').exists():
            eof.publish(String(data=json.dumps(playback['counts'])));spin()
            if time.monotonic()>deadline:raise RuntimeError('Navigation did not drain')
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:spin()
    except BaseException as exc:
        error=str(exc);raise
    finally:
        for role in ['player','seg','map','nav']:
            for label,p in children:
                if label==role:stop(p)
        for log in logs:log.close()
        write(out/'examples.json',samples)
        write(out/'run_result.json',dict(error=error,vehicle_control_started=False,
            children=[dict(role=k,exit_code=p.returncode) for k,p in children]))
        monitor.destroy_node();rclpy.try_shutdown()
    if any(p.returncode for k,p in children):raise RuntimeError('A replay role failed during shutdown')
    result=summary(out);write(out/'metrics.json',result)
    print(json.dumps(dict(mode=out.name,**result)),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,default=Path('/media/router/recording2/Lidar_Camera_Data/20261013T010131Z_field_all_unlimited'))
    p.add_argument('--offset',type=float,default=9000.)
    p.add_argument('--duration',type=float,default=30.)
    p.add_argument('--mode',choices=['compare','dual','fast'],default='compare')
    p.add_argument('--domain',type=int,default=193)
    p.add_argument('--output',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--navigation',choices=['python','cpp'],default=None)
    args=p.parse_args()
    if not 1<=args.domain<=199:p.error('Use a private domain between 1 and 199')
    out=args.output or WS/'data/analysis'/datetime.datetime.now(datetime.timezone.utc).strftime('dual_replay_%Y%m%dT%H%M%SZ')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg,raw=prepare(args.session.resolve(),args.offset,args.duration,out)
    if args.navigation:cfg['navigation_backend']=args.navigation
    print('OUTPUT '+str(out),flush=True)
    if args.prepare_only:return
    modes=['fast','dual'] if args.mode=='compare' else [args.mode]
    results={}
    try:
        for i,mode in enumerate(modes):
            results[mode]=run(cfg,out/mode,args.domain+i,mode=='dual')
    finally:
        unchanged=all(stat(path)==before for path,before in raw.items())
        write(out/'comparison.json',dict(results=results,source_files_unchanged=unchanged,
              source_selection=read(out/'source_selection.json'),vehicle_control_started=False))
    if not unchanged:raise RuntimeError('Source file metadata changed during replay')


if __name__=='__main__':main()
