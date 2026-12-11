"""Check complete original-message coverage, map provenance and decodable video."""
from bindings import *
import argparse,csv,math,subprocess,collections
import numpy as np
from offline_video import indexed_rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--short',action='store_true');a=p.parse_args()
    out=Path(a.input);summary=read(out/'summary.json');cfg=read(out/'run_config.json');video=read(out/'video_summary.json')
    assert summary['completed'] and (a.short or summary['full_bag_reached_end']),summary
    base=read(cfg.get('base_config_file',ROOT/'config/run.json'))
    rows,kinds,start,end=indexed_rows(base,cfg.get('source_start_offset_s',0),cfg['duration_s'] if a.short else None)
    counts=collections.Counter();image_ids={};ledger_count=0
    with (out/'source_messages.csv').open() as f:
        for old,new in zip(rows,csv.DictReader(f),strict=True):
            kind=kinds[int(old['kind'])]
            assert new['kind']==kind
            for k,s in [('file','file'),('id','id'),('stamp_ns','stamp'),('record_ns','record')]:assert int(new[k])==int(old[s])
            assert len(new['cdr_sha256'])==64
            counts[kind]+=1;ledger_count+=1
            if kind=='image':image_ids[(int(new['file']),int(new['id']))]=new
    assert dict(counts)==summary['processed']==summary['expected']
    inferred=set();mapped=[];first_record=None;last_record=None
    with (out/'frames.jsonl').open() as f:
        for line in f:
            r=json.loads(line);source=r['source'];key=(source['file'],source['id'])
            assert key in image_ids and key not in inferred;inferred.add(key)
            assert r['segmented'] and source['cdr_sha256']==image_ids[key]['cdr_sha256']
            if first_record is None:first_record=r['source_record_ns']
            last_record=r['source_record_ns']
            if r['mapped']:
                assert r['world_transform_count']==1 and r['coordinate_input']=='raw_lidar_at_each_point_time'
                assert abs(r['source_stamp_ns']-r['cloud_stamp_ns'])<=60_000_000
                mapped.append(r['source_stamp_ns'])
    assert inferred==set(image_ids) and len(inferred)==summary['images_inferred']
    assert len(mapped)==summary['map_accepted'] and all(x<y for x,y in zip(mapped,mapped[1:]))
    semantic_counts={};maps={}
    for name in ['semantic_map','semantic_xy']:
        with np.load(out/(name+'.npz'),allow_pickle=False) as m:
            labels=m['semantic'];assert set(np.unique(labels)).issubset({0,1,2,3,65535})
            assert np.isfinite(m['xyzi']).all() and np.isfinite(m['confidence']).all() and np.isfinite(m['probability']).all()
            assert np.all((m['confidence']>=0)&(m['confidence']<=1.00001))
            assert np.all((m['probability']>=0)&(m['probability']<=1.00001))
            np.testing.assert_allclose(m['origin'],cfg['navigation']['geodetic_origin'])
            assert str(m['model_id'])==cfg['model_id'] and str(m['frame_id'])==cfg['navigation']['frame_id']
            assert not m['harvest_confirmed'].any()
            observed=m['observation_count']>0
            assert np.all(m['first_ns'][observed]<=m['last_ns'][observed])
            assert np.all(m['source_point_index'][observed]>=0) if 'source_point_index' in m else np.all(m['last_source_point_index'][observed]>=0)
            semantic_counts[name]={str(c):int(((labels==c)&m['active']).sum()) for c in [0,1,2,3,65535]}
            maps[name]=dict(records=len(labels),active=int(m['active'].sum()),conflict=int((((m['flags']&12)!=0)&m['active']).sum()))
    source_frames=[json.loads(l) for l in (out/'source_frames.jsonl').open()]
    assert [r['camera_stamp_ns'] for r in source_frames]==mapped
    delta_stamps=[]
    for path in sorted((out/'deltas').glob('*.npz')):
        with np.load(path,allow_pickle=False) as d:
            assert int(d['counts'].sum())==len(d['records']);delta_stamps.extend(map(int,d['stamps']))
    assert delta_stamps==mapped
    last_camera=None;video_count=0;shown_images=set()
    with (out/'video_frames.jsonl').open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);assert r['frame']==i and abs(r['video_time_s']-i/cfg['video_fps'])<1e-8
            if r['camera']:
                cam=r['camera'];key=(cam['file'],cam['id']);assert key in image_ids
                shown_images.add(key)
                assert cam['record_ns']<=cfg['start_ns']+round(r['video_time_s']*1e9)+1000
                if last_camera is not None:assert cam['record_ns']>=last_camera
                last_camera=cam['record_ns']
            video_count+=1
    expected_frames=math.ceil(cfg['duration_s']*cfg['video_fps']-1e-6)
    assert video_count==video['frames']==expected_frames
    last_tick=cfg['start_ns']+round((video_count-1)/cfg['video_fps']*1e9)
    expected_last=max(int(r['record_ns']) for r in image_ids.values() if int(r['record_ns'])<=last_tick)
    assert last_camera==expected_last
    probe=json.loads(subprocess.check_output([str(ROOT/'tools/ffmpeg/usr/bin/ffprobe'),'-v','error','-show_streams','-show_format',
        '-of','json',str(out/'semantic_mapping_full.mp4')],text=True))
    stream=next(s for s in probe['streams'] if s['codec_type']=='video')
    assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
    assert [stream['width'],stream['height']]==[1600,900] and int(stream['nb_frames'])==expected_frames
    assert abs(float(probe['format']['duration'])-expected_frames/cfg['video_fps'])<.01
    error_file=out/'video_decode_errors.log'
    with error_file.open('w') as f:
        subprocess.run([cfg['ffmpeg'],'-v','error','-threads','2','-i',str(out/'semantic_mapping_full.mp4'),'-an','-f','null','-'],
            stdout=subprocess.DEVNULL,stderr=f,check=True)
    assert not error_file.read_text().strip(),'Video decode emitted errors'
    before=read(cfg.get('raw_files_before',ROOT/'evidence/raw_files_before.json'))
    assert all(all(stat(p)[k]==v[k] for k in ['size','mtime_ns','inode']) for p,v in before.items())
    result=dict(passed=True,full_bag=summary['full_bag_reached_end'],all_original_messages_checked=ledger_count,
        all_camera_frames_inferred=len(inferred),accepted_map_observations=len(mapped),deltas_match_accepted_frames=True,
        source_camera_record_range_ns=[first_record,last_record],video_frames=video_count,
        distinct_images_shown_in_constant_rate_video=len(shown_images),
        video_duration_s=float(probe['format']['duration']),video_sha256=sha(out/'semantic_mapping_full.mp4'),
        complete_video_decode_without_errors=True,no_future_camera_images_in_video=True,
        map_counts=maps,active_semantic_counts=semantic_counts,raw_files_unchanged=True,
        model_id=cfg['model_id'],map_origin=cfg['navigation']['geodetic_origin'],evaluation_metrics_displayed=False)
    write(out/'verification.json',result);write(out/'video_probe.json',probe);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
