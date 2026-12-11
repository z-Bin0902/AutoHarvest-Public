"""Select eight real scenes; index only their allowed camera/LiDAR windows."""
from bindings import *
import copy,sqlite3,struct,collections
import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from autohar_data_capture_interfaces.msg import GnssNav
from bag_index import TOPICS


def label(seconds):
    return f'{int(seconds)//60:02d}:{seconds%60:04.1f}'


def main():
    candidates=read(ROOT/'evidence/scene_candidates.json')
    split_path=SPLIT/'causal_clips.json';all_clips=read(split_path)['records']
    selected=[(1,'田埂转弯'),(4,'未收获与已收获边界'),(8,'田块边缘'),(9,'田间道路'),
              (12,'已收获行列'),(16,'路边人员'),(17,'机械与道路'),(24,'强光阴影下的收获边界')]
    base=read(ROOT/'config/run.json');plans=[];all_raw={}
    for number,(candidate,title) in enumerate(selected,1):
        item=candidates[candidate];anchor=item['frame'];bag=Path(anchor['source_bag']);session=bag.parent.name
        meta_path=bag/'metadata.yaml';meta=yaml.safe_load(meta_path.read_text())['rosbag2_bagfile_information']
        bag_start=meta['starting_time']['nanoseconds_since_epoch'];bag_end=bag_start+meta['duration']['nanoseconds']
        anchor_ns=anchor['recorder_ns'];gif_start=anchor_ns-2_000_000_000;gif_end=gif_start+5_000_000_000
        same=[r for r in all_clips if r['family'].split('/')[0]==session]
        counts=dict(collections.Counter(r['partition'] for r in same))
        if item['group']=='1006':
            allowed=[f['recorder_ns'] for r in same if r['partition']=='val' for f in r['frames']]
            start=min(allowed)+500_000_000;end=max(allowed)-500_000_000
            assert start<gif_start<gif_end<end
            assert not any(start<=f['recorder_ns']<=end for r in same if r['partition']=='test' for f in r['frames'])
            partition='val';roi=868
        else:
            assert counts.get('test',0)==0
            start=anchor_ns-14_000_000_000;end=anchor_ns+5_000_000_000
            partition='train';roi=1240
        assert bag_start<start<end<bag_end
        key=f'{number:02d}';dirpath=ROOT/'config'/key;dirpath.mkdir(exist_ok=True)
        arrays={kind:[] for kind in TOPICS};raw={str(meta_path):stat(meta_path)};origin=None
        for filemeta in meta['files']:
            fstart=filemeta['starting_time']['nanoseconds_since_epoch'];fend=fstart+filemeta['duration']['nanoseconds']
            if fend<start-3_000_000_000 or fstart>end+1_000_000_000:continue
            path=bag/filemeta['path'];raw[str(path)]=stat(path);file_number=int(path.stem.rsplit('_',1)[1])
            con=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True);con.execute('PRAGMA query_only=ON')
            topics={name:tid for tid,name in con.execute('SELECT id,name FROM topics')}
            for kind,topic in TOPICS.items():
                lo=start-3_000_000_000 if kind in ['gnss','imu'] else start
                hi=end+1_000_000_000 if kind in ['gnss','imu'] else end
                for mid,record,header in con.execute('SELECT id,timestamp,substr(data,5,8) FROM messages WHERE topic_id=? AND timestamp>=? AND timestamp<=? ORDER BY timestamp,id',(topics[topic],lo,hi)):
                    seconds,nanos=struct.unpack('<iI',header);arrays[kind].append((seconds*10**9+nanos,record,mid,file_number))
                    if kind=='gnss' and origin is None:
                        payload=con.execute('SELECT data FROM messages WHERE id=?',(mid,)).fetchone()[0]
                        msg=deserialize_message(payload,GnssNav)
                        geo=[msg.latitude_deg,msg.longitude_deg,msg.ellipsoid_height_m]
                        if np.isfinite(geo).all() and abs(geo[0])>1 and abs(geo[1])>1:origin=geo
            con.close()
        assert origin is not None and all(arrays.values())
        data={}
        for kind,rows in arrays.items():
            a=np.array(sorted(rows,key=lambda row:row[1]),dtype=np.int64);prefix=TOPICS[kind].strip('/').replace('/','_')
            for j,field in enumerate(['header','recorder','id','file']):data[prefix+'_'+field]=a[:,j]
        index=dirpath/'source_timestamp_indexes.npz';np.savez_compressed(index,**data)
        raw_path=dirpath/'raw_files_before.json';write(raw_path,raw);all_raw.update(raw)
        cfg=copy.deepcopy(base);cfg.update(session=session,bag=str(bag),start_ns=start,end_ns=end,duration_s=(end-start)/1e9,
            timestamp_index=str(index),roi_bottom=roi,source_scope='Explicit 5-second scene with preceding local-map accumulation; frozen train/validation scope',
            split=partition,component=key,source_mode='ordered_offline_replay',runtime=str(ROOT/'runtime/bin/python'),
            engine=str(ROOT/'models/segformer_b0_fp16.engine'),ffmpeg=str(ROOT/'tools/ffmpeg/usr/bin/ffmpeg'),
            raw_files_before=str(raw_path),video_bounds_m=[-120,-120,120,120],scene_title=f'{key} {title}',
            scope_label=f'{label((start-bag_start)/1e9)}—{label((end-bag_start)/1e9)}',
            video_extent_source=dict(use='fixed 240 m local display window; pose uses only original GNSS/IMU'),
            gif_start_s=(gif_start-start)/1e9,gif_duration_s=5.,bag_start_ns=bag_start)
        cfg['navigation'].update(geodetic_origin=origin,origin_mode='configured',frame_id=f'harvest_enu_{session[:8]}_{key}',camera_roi_bottom=roi)
        config=dirpath/'run.json';write(config,cfg)
        plan=dict(id=key,title=title,session=session,config=str(config),duration_s=cfg['duration_s'],
            gif_start_s=cfg['gif_start_s'],gif_duration_s=5.,source_scope_label=cfg['scope_label'],
            gif_source_range_s=[(gif_start-bag_start)/1e9,(gif_end-bag_start)/1e9],candidate=item,
            source_family_counts=counts,split=partition,roi_bottom=roi,index_sha256=sha(index),
            original_metadata_sha256=sha(meta_path),topic_counts={k:len(v) for k,v in arrays.items()},
            test_camera_or_cloud_payloads_read=False,selection_basis='Visual scene variety; no label or model-score based selection')
        plans.append(plan);print(json.dumps({k:plan[k] for k in ['id','title','duration_s','topic_counts','split']},ensure_ascii=False),flush=True)
    write(ROOT/'evidence/raw_files_before.json',all_raw)
    write(ROOT/'config/highlights.json',dict(scenes=plans,count=len(plans),duration_each_s=5.,
        split_manifest_sha256=sha(SPLIT/'split_manifest.json'),causal_clips_sha256=sha(split_path),
        semantic_source='Frozen segformer_extended; no labels used for map construction'))


if __name__=='__main__':main()
