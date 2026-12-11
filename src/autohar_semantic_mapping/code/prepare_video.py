"""Read-only inventory and frozen-metric binding for the complete-recording video."""
from bindings import *
import csv,datetime,subprocess
import numpy as np
import yaml
from resource_guard import check

def main():
    full=Path('/home/router/Data/semantic_mapping_full_20261026T014352Z')
    frozen=read(full/'config/run.json');cfg=read(ROOT/'config/run.json')
    scope=read(full/'evidence/split_session_audit.json')
    assert not scope['test_families'] and scope['source_session']==frozen['source_session']
    inventory=[];empty=[];locations=[];seen=set()
    for storage in ['/data/Lidar_Camera_Data','/media/router/recording2/Lidar_Camera_Data',
            '/media/router/Store/Lidar_Camera_Data','/home/router/Data/ws_AutoHar_v2.0/data/sync_capture']:
        base=Path(storage);locations.append(dict(path=storage,accessible=base.is_dir()))
        if not base.is_dir():continue
        for session in sorted(base.iterdir()):
            if not session.is_dir():continue
            path=session/'rosbag2/metadata.yaml'
            if not path.exists():empty.append(str(session));continue
            identity=(path.stat().st_dev,path.stat().st_ino)
            if identity in seen:continue
            seen.add(identity)
            d=yaml.safe_load(path.read_text())['rosbag2_bagfile_information']
            topics={x['topic_metadata']['name']:x['message_count'] for x in d['topics_with_message_count']}
            inventory.append(dict(session=session.name,storage=storage,duration_s=d['duration']['nanoseconds']/1e9,
                topics=topics,metadata=str(path),metadata_sha256=sha(path),
                size_bytes=sum((path.parent/f).stat().st_size for f in d['relative_file_paths'] if (path.parent/f).exists()),
                missing_bag_files=[f for f in d['relative_file_paths'] if not (path.parent/f).exists()],
                has_four_sensor_topics=all(topics.get(t,0)>0 for t in ['/camera/image_raw','/iv_points','/imu/data','/gnss/nav']),
                continuous_pose_and_split_audited=session.name==frozen['source_session']))
    write(ROOT/'evidence/data_inventory.json',dict(locations=locations,recordings=inventory,
        directories_without_metadata=empty,metadata_is_not_proof_of_continuous_usable_support=True))
    scores=RESEARCH/'detailed_scores_20261023/summary.csv'
    with scores.open(encoding='utf-8-sig') as f:
        metrics=[r for r in csv.DictReader(f) if r['method_id']=='segformer_extended' and r['domain']=='image_pixels']
    for row in metrics:
        assert sha(Path(row['source_path']))==row['source_sha256']
    metric=dict(model_id=cfg['model_id'],domain='image_pixels',metric_kind='previous frozen 2D evaluation',
        val_miou=float(next(r['miou'] for r in metrics if r['split']=='val')),
        val_samples=int(next(r['samples'] for r in metrics if r['split']=='val')),
        test_miou=float(next(r['miou'] for r in metrics if r['split']=='test')),
        test_samples=int(next(r['samples'] for r in metrics if r['split']=='test')),
        score_table=str(scores),score_table_sha256=sha(scores),source_rows=metrics,
        current_frame_miou=None,map_accuracy=None,new_test_evaluation_performed=False,
        engine_numeric_validation=read(ROOT/'evidence/engine_validation.json'))
    protected=read(ROOT/'evidence/protected_before.json')
    for name in ['config.json','preprocessor_config.json','model.safetensors']:
        p=NEW_MODEL/name;assert sha(p)==protected[str(p)]['sha256']
    write(ROOT/'config/frozen_metrics.json',metric)
    cfg.update(runtime=str(ROOT/'runtime/bin/python'),engine=str(ROOT/'models/segformer_b0_fp16.engine'),
        session=frozen['source_session'],bag=frozen['bag'],start_ns=frozen['bag_start_ns'],
        end_ns=frozen['bag_start_ns']+frozen['bag_duration_ns'],duration_s=frozen['bag_duration_ns']/1e9,
        timestamp_index=frozen['timestamp_index'],roi_bottom=frozen['roi_bottom'],
        source_scope='Full user-selected original recording; train+val demonstration, no test data or scoring',
        split='train+val',component='full_session',source_mode='ordered_offline_replay',
        video_fps=10,video_width=1600,video_height=900,map_rate_hz=5.,
        playback_rate=1.,ffmpeg=str(ROOT/'tools/ffmpeg/usr/bin/ffmpeg'))
    cfg['navigation'].update(geodetic_origin=frozen['origin'],origin_mode='configured',
        frame_id='harvest_enu_images1',camera_roi_bottom=cfg['roi_bottom'])
    # Earlier full-session positions determine only the display extent, never pose or semantics.
    with Path(frozen['trajectory']).open() as f:r=list(csv.DictReader(f))
    xy=np.array([[float(v['imu_e_m']),float(v['imu_n_m'])] for v in r])
    cfg['video_bounds_m']=[*np.floor(xy.min(0)-80),*np.ceil(xy.max(0)+80)]
    cfg['video_extent_source']=dict(path=frozen['trajectory'],use='display bounds only; no poses loaded for mapping')
    write(ROOT/'config/run.json',cfg);write(ROOT/'evidence/input_scope.json',scope)
    write(ROOT/'evidence/raw_files_before.json',read(full/'evidence/bag_stats_before.json'))
    write(ROOT/'evidence/resource_admission.json',check())
    print(json.dumps(dict(recordings=len(inventory),without_metadata=len(empty),duration_s=cfg['duration_s'],
        val_miou=metric['val_miou'],test_miou=metric['test_miou'],video_bounds_m=cfg['video_bounds_m']),ensure_ascii=False))

if __name__=='__main__':main()
