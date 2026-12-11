"""Lossless ordered replay into the same pose/projection/native map cores.

No ROS publisher or sensor is started. All original camera frames are inferred.
Map selection is 5 Hz in source time, independent of computer/playback speed.
"""
from bindings import *
from collections import OrderedDict,Counter,deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import argparse,math,queue,sqlite3,threading,time,traceback,resource
import numpy as np,cv2
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image,Imu,PointCloud2
from autohar_data_capture_interfaces.msg import GnssNav
from autohar_segformer.images import decode_rgb
from pkg_harvester_localization.camera_color import CameraColorizer
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from navigation_v4 import NavigationMap
from incremental_node import LiveMap as GeometryCore
from native_map import NativeMap
from semantic_core import Observation
from probability_contract import sampled_probabilities
from rigid_reference import sample_reference,contract
from raw_messages import LazyMessage,raw_stamp
from trt_predictor import TensorRTPredictor
from resource_guard import check
from video_render import VideoRenderer
from bag_index import TOPICS

def indexed_rows(cfg,offset=0.,duration=None):
    kinds=list(TOPICS);parts=[]
    dtype=[('record','<i8'),('stamp','<i8'),('id','<i8'),('file','<i4'),('kind','i1')]
    start=cfg['start_ns']+round(offset*1e9);end=cfg['end_ns'] if duration is None else min(cfg['end_ns'],start+round(duration*1e9))
    with np.load(cfg['timestamp_index'],allow_pickle=False) as z:
        for n,kind in enumerate(kinds):
            prefix=TOPICS[kind].strip('/').replace('/','_');records=z[prefix+'_recorder']
            lo=start-3_000_000_000 if duration is not None and kind in ['imu','gnss'] else start
            hi=end+1_000_000_000 if duration is not None and kind in ['imu','gnss'] else end
            good=(records>=lo)&(records<=hi);a=np.empty(int(good.sum()),dtype=dtype)
            for target,source in [('record','recorder'),('stamp','header'),('id','id'),('file','file')]:a[target]=z[prefix+'_'+source][good]
            a['kind']=n;parts.append(a)
    rows=np.concatenate(parts);rows.sort(order=['record','file','id'])
    return rows,kinds,start,end

class Reader:
    def __init__(self,cfg,rows,kinds):
        self.cfg=cfg;self.rows=rows;self.kinds=kinds;self.items=queue.Queue(3072)
        self.done=threading.Event();self.stop=threading.Event();self.error=None;self.bytes=0
        self.thread=threading.Thread(target=self.read,name='read-only-original-recording',daemon=True)
        self.thread.start()
    def read(self):
        connections={}
        try:
            for offset in range(0,len(self.rows),768):
                if self.stop.is_set():break
                batch=self.rows[offset:offset+768];loaded={}
                for number in np.unique(batch['file']):
                    number=int(number)
                    if number not in connections:
                        p=Path(self.cfg['bag'])/f'rosbag2_{number}.db3'
                        con=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
                        con.execute('PRAGMA query_only=ON');con.execute('PRAGMA cache_size=-32768')
                        connections[number]=(con,dict(con.execute('SELECT id,name FROM topics')))
                        if len(connections)>2:connections.pop(next(iter(connections)))[0].close()
                    con,topics=connections[number];ids=list(map(int,batch['id'][batch['file']==number]))
                    query='SELECT id,topic_id,timestamp,data FROM messages WHERE id IN ('+','.join('?' for _ in ids)+') ORDER BY id'
                    for mid,topic,record,payload in con.execute(query,ids):loaded[(number,mid)]=(topics[topic],record,payload)
                for row in batch:
                    if self.stop.is_set():break
                    number=int(row['file']);kind=self.kinds[int(row['kind'])]
                    topic,record,payload=loaded.pop((number,int(row['id'])))
                    assert topic==TOPICS[kind] and record==int(row['record']) and raw_stamp(payload)==int(row['stamp'])
                    item=(row.copy(),payload,hashlib.sha256(payload).hexdigest())
                    while not self.stop.is_set():
                        try:self.items.put(item,timeout=.1);break
                        except queue.Full:pass
                    self.bytes+=len(payload)
        except BaseException:self.error=traceback.format_exc()
        finally:
            for con,_ in connections.values():con.close()
            self.done.set()
    def __iter__(self):
        while not (self.done.is_set() and self.items.empty()):
            if self.error:raise RuntimeError(self.error)
            try:yield self.items.get(timeout=.1)
            except queue.Empty:continue
        if self.error:raise RuntimeError(self.error)
    def close(self):self.stop.set();self.thread.join(timeout=10)

def frequency(values):
    return (len(values)-1)*1e9/(values[-1]-values[0]) if len(values)>1 and values[-1]>values[0] else 0.

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--start-offset',type=float,default=0.)
    ap.add_argument('--duration',type=float);ap.add_argument('--config',default=str(ROOT/'config/run.json'))
    ap.add_argument('--baseline-v3',action='store_true',help='Explicit comparison only: old navigation without quality gate')
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);(out/'deltas').mkdir()
    cfg=read(args.config);cfg['base_config_file']=str(Path(args.config).resolve());rows,kinds,start,end=indexed_rows(cfg,args.start_offset,args.duration)
    cfg.update(start_ns=start,end_ns=end,duration_s=(end-start)/1e9,source_start_offset_s=args.start_offset)
    cfg['navigation_variant']='v3_baseline' if args.baseline_v3 else 'v4_quality_gate'
    cfg['navigation']['quality_gate_enabled']=not args.baseline_v3
    cfg['scene_title']+=(' · 修改前' if args.baseline_v3 else ' · 修改后')
    write(out/'run_config.json',cfg);write(out/'resource_before.json',check());write(out/'pose_reference_contract.json',contract(cfg['navigation']['frame_id']))
    write(out/'runtime_manifest.json',dict(files={str(p.relative_to(ROOT)):sha(p) for folder in ['code','config']
        for p in (ROOT/folder).rglob('*') if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts},
        timestamp_index_sha256=sha(Path(cfg['timestamp_index'])),raw_inputs_opened_read_only=True,
        geometry='Existing raw-point projection and native semantic map',
        display_overlay='Bilinear logit restoration at 490x374 display raster; map probabilities sampled at original pixels'))
    raw_before=read(cfg.get('raw_files_before',ROOT/'evidence/raw_files_before.json'))
    def unchanged():return all(all(stat(p)[k]==v[k] for k in ['size','mtime_ns','inode']) for p,v in raw_before.items())
    assert unchanged(),'Original bag attributes changed'
    assert read(ROOT/'evidence/engine_validation.json')['passed']
    cv2.setNumThreads(1);begin=time.monotonic();predictor=TensorRTPredictor(cfg)
    write(out/'model.json',predictor.info);warmup_s=time.monotonic()-begin
    nav_class=NavigationMap
    if args.baseline_v3:
        from navigation_v3 import NavigationMap as nav_class
    nav=nav_class(cfg['navigation'],'fused',out/'navigation',session_start_ns=start)
    native=NativeMap(cfg);camera=CameraColorizer(cfg['navigation'],projection=cfg['projection'])
    geo=SimpleNamespace(nav=nav,navcfg=cfg['navigation'],camera=camera,clouds=OrderedDict(),
        nav_lock=threading.Lock(),cache_lock=threading.Lock())
    render=VideoRenderer(cfg,out);reader=Reader(cfg,rows,kinds)
    inference=ThreadPoolExecutor(max_workers=1,thread_name_prefix='frozen-segformer')
    def infer(msg):
        rgb=decode_rgb(msg);boxed,timing=predictor.predict(rgb);return rgb,boxed,timing
    counts=Counter();expected=Counter(kinds[int(k)] for k in rows['kind']);reasons=Counter();sources={};pending=deque()
    camera_times=deque();map_times=deque();wall_times=deque(maxlen=50);predict_times=deque(maxlen=50);map_durations=deque(maxlen=50)
    last_bucket=-1;segmented=0;attempted=0;accepted=0;last_record=start;last_guard=0.;last_progress=0.;last_map_ms=0.
    delta_arrays=[];delta_frames=[];chunk_no=0;failure=None;completed=False;last_video_record=start
    ledger=(out/'source_messages.csv').open('w');ledger.write('kind,file,id,stamp_ns,record_ns,cdr_sha256\n')
    frames=(out/'frames.jsonl').open('w')
    def flush_deltas():
        nonlocal chunk_no
        if not delta_arrays:return
        path=out/'deltas'/f'{chunk_no:05d}.npz'
        np.savez_compressed(path,records=np.concatenate(delta_arrays),stamps=np.array([x[0] for x in delta_frames],np.int64),
            counts=np.array([x[1] for x in delta_frames],np.int32))
        delta_arrays.clear();delta_frames.clear();chunk_no+=1
    def process_image(item):
        nonlocal last_bucket,segmented,attempted,accepted,last_map_ms,last_video_record
        t,record,future,source=item
        render.fill_to(record);last_video_record=record
        rgb,boxed,timing=future.result();segmented+=1
        camera_times.append(t);wall_times.append(time.monotonic_ns());predict_times.append(timing['predictor_ms'])
        while camera_times and camera_times[0]<t-5_000_000_000:camera_times.popleft()
        while map_times and map_times[0]<t-5_000_000_000:map_times.popleft()
        bucket=(t-start)//round(1e9/cfg['map_rate_hz']);reason='source_time_5hz_schedule';mapped=False
        visible=0;map_ms=None;cloud_stamp=None;pose_chain=None
        if bucket>last_bucket:
            attempted+=1;last_bucket=bucket;started=time.monotonic_ns()
            try:
                g=GeometryCore.geometry_for(geo,t);s=g['sources'];uv=np.column_stack([s['u'],s['v']])
                prob=sampled_probabilities(boxed,uv,original_shape=rgb.shape[:2])
                source_map=dict(camera_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],roi_bottom=cfg['roi_bottom'],
                    image_source=source,cloud_source=sources[('cloud',g['cloud_stamp'])],
                    source_time_domain='original source headers and original per-point timestamps',pose_quality=g['pose_quality'])
                obs=Observation(packet_id=f'{cfg["session"]}/{t}/{g["cloud_stamp"]}',timestamp_ns=t,
                    session=cfg['session'],model_id=cfg['model_id'],frame_id=cfg['navigation']['frame_id'],
                    origin=tuple(cfg['navigation']['geodetic_origin']),pose_chain=g['chain'],xyz=g['world'][:,:3],
                    probability=prob,pixels=uv,valid=np.ones(len(uv),bool),point_index=s['point_index'],point_time_ns=s['point_time_ns'],source=source_map)
                delta,reason=native.observe(obs,np.concatenate([g['geometry_world'],g['world']]),
                    np.concatenate([g['geometry_origins'],g['origins']]),g['rgb'])
                if reason is None:
                    reference=sample_reference(list(nav.poses),t,cfg['navigation']);render.update_map(delta,reference,t)
                    delta_arrays.append(delta);delta_frames.append((t,len(delta)))
                    if len(delta_arrays)>=50:flush_deltas()
                    accepted+=1;map_times.append(t);mapped=True;visible=len(uv);cloud_stamp=g['cloud_stamp'];pose_chain=g['chain']
            except PoseSupportError as exc:reason=str(exc)
            map_ms=(time.monotonic_ns()-started)/1e6
            if mapped:map_durations.append(map_ms);last_map_ms=float(np.mean(map_durations))
            if not mapped:reasons[reason]+=1
        status='已融合当前可见观测；地图以 IMU 原点定位' if mapped else ('按源时间 5 Hz 建图；本帧分割已更新' if reason=='source_time_5hz_schedule' else '本帧地图跳过：'+str(reason))
        perf=dict(source_hz=frequency(camera_times),pipeline_fps=frequency(wall_times),map_source_hz=frequency(map_times),
            predictor_ms=float(np.mean(predict_times)),map_ms=last_map_ms)
        # Image source time, never a future pose from receipt look-ahead.
        try:current_reference=sample_reference(list(nav.poses),t,cfg['navigation'])
        except PoseSupportError:current_reference=None
        candidates=[q for qt,q in getattr(nav,'pose_quality',{}).items() if qt<=t]
        render.update_pose(current_reference,candidates[-1] if candidates else None)
        render.update_image(rgb,boxed,record,source,status,perf)
        row=dict(source_stamp_ns=t,source_record_ns=record,source=source,segmented=True,mapped=mapped,reason=reason,
            cloud_stamp_ns=cloud_stamp,pose_chain=pose_chain,visible_points=visible,map_ms=map_ms,
            world_transform_count=1 if mapped else 0,coordinate_input='raw_lidar_at_each_point_time',
            timing=timing,complete_mono_ns=time.monotonic_ns(),rates=perf)
        row['prediction_logits_sha256']=hashlib.sha256(boxed.tobytes()).hexdigest()
        frames.write(json.dumps(row,separators=(',',':'))+'\n');frames.flush()
    def drain(now,final=False):
        # One second of original receipt-time look-ahead allows original sensor
        # reorder, cloud point times and nearest camera bracketing to complete.
        # Geometric interpolation still rejects missing support and chain gaps.
        while pending and (final or now-pending[0][1]>=1_000_000_000):process_image(pending.popleft())
    try:
        for row,payload,digest in reader:
            kind=kinds[int(row['kind'])];t=int(row['stamp']);record=int(row['record']);last_record=record
            source=dict(kind=kind,file=int(row['file']),id=int(row['id']),stamp_ns=t,record_ns=record,cdr_sha256=digest)
            counts[kind]+=1;ledger.write(f'{kind},{source["file"]},{source["id"]},{t},{record},{digest}\n')
            if kind in ['imu','gnss']:
                msg=deserialize_message(payload,Imu if kind=='imu' else GnssNav);nav.push(kind,msg,record)
            elif kind=='cloud':
                geo.clouds[t]=LazyMessage(payload,PointCloud2);sources[(kind,t)]=source
                while len(geo.clouds)>48:
                    old,_=geo.clouds.popitem(last=False);sources.pop(('cloud',old),None)
            else:
                msg=LazyMessage(payload,Image,image=True);camera.add_image(msg);pending.append((t,record,inference.submit(infer,msg),source))
            drain(record)
            now=time.monotonic()
            if now-last_guard>10:check();last_guard=now
            if now-last_progress>5:
                progress=dict(status='running',source_progress_s=(last_record-start)/1e9,duration_s=cfg['duration_s'],
                    messages=dict(counts),segmented=segmented,map_attempted=attempted,map_accepted=accepted,
                    skipped=dict(reasons),wall_s=now-begin,video_frames=render.index,reader_bytes=reader.bytes,
                    average_segmentation_throughput_fps=segmented/max(1,now-begin))
                write(out/'progress.json',progress);print(json.dumps(progress,separators=(',',':')),flush=True);last_progress=now
        nav.finish();drain(last_record,True);flush_deltas()
        assert dict(counts)==dict(expected),(counts,expected)
        assert segmented==counts['image']
        completed=True
    except BaseException:failure=traceback.format_exc();raise
    finally:
        reader.close();inference.shutdown(wait=True,cancel_futures=True);ledger.close();frames.close()
        nav.save(dict(ordered_original_replay=True,all_expected_received=dict(counts)==dict(expected)));nav.close()
        records=native.export();np.savez_compressed(out/'map_evidence.npz',records=records)
        for layer,name in [(0,'semantic_map'),(1,'semantic_xy')]:
            np.savez_compressed(out/(name+'.npz'),**native.friendly(records[records['layer']==layer]))
        with (out/'source_frames.jsonl').open('w') as f:
            for r in native.frames:f.write(json.dumps(r,separators=(',',':'))+'\n')
        stats=native.stats();native.close()
        render.close(completed,end if completed else last_video_record)
        summary=dict(completed=completed,full_bag_reached_end=completed and args.start_offset==0 and args.duration is None,
            expected=dict(expected),processed=dict(counts),images_inferred=segmented,map_attempted=attempted,map_accepted=accepted,
            map_skipped=dict(reasons),native_map=stats,source_duration_s=(end-start)/1e9,wall_s=time.monotonic()-begin,
            model_warmup_s=warmup_s,average_offline_throughput_fps=segmented/max(1,time.monotonic()-begin),
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,raw_files_unchanged=unchanged(),
            gpu_training_started=False,ros_publishers_started=False,existing_program_signalled=False,
            video_frames=render.index,failure=failure)
        write(out/'summary.json',summary);write(out/'progress.json',dict(status='complete' if completed else 'failed',**summary))
        print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
