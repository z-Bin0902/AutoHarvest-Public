"""Eight distinct recording dates, each with scoped raw data and real navigation."""
from discover_batches import *
from prepare_highlights import label
import copy,struct
from sensor_msgs.msg import Image as RosImage,CameraInfo
from autohar_segformer.images import decode_rgb
from PIL import Image,ImageDraw,ImageFont
from bag_index import TOPICS


def main():
    base=read(ROOT/'config/run.json');audit=read(ROOT/'evidence/navigation_candidates.json')
    candidates=audit['candidates']+read(ROOT/'evidence/day5_candidate_windows.json')
    overrides=read(ROOT/'evidence/candidate_overrides.json') if (ROOT/'evidence/candidate_overrides.json').exists() else {}
    existing={p['id']:p for p in read(ROOT/'config/highlights.json')['scenes']}
    previous=Path('/home/router/Data/semantic_mapping_highlights_20261027T134121Z')
    oldplan=read(previous/'config/highlights.json')['scenes'][7];oldcfg=read(oldplan['config'])
    dates=['20261004','20261005','20261006','20261007','20261009','20261010','20261011','20261013']
    selection=[dict(session=oldplan['session'],metadata=str(Path(oldcfg['bag'])/'metadata.yaml'),
        start_ns=oldcfg['start_ns'],end_ns=oldcfg['end_ns'],duration_s=oldcfg['duration_s'],
        bag_start_ns=oldcfg['bag_start_ns'],offset_s=oldplan['candidate']['frame']['recorder_ns']/1e9,
        gif_start_s=oldcfg['gif_start_s'],split='val',roi_bottom=868,registered_scope=oldplan)]
    for date in dates[1:]:
        choices=[x for x in candidates if x['session'].startswith(date) and x['rejection'] is None and x['displacement_m']>1]
        assert choices,date
        c=copy.deepcopy(overrides.get(date,max(choices,key=lambda c:c['displacement_m'])));c.update(gif_start_s=12.,split='train' if date=='20261007' else 'unlabelled_raw_demonstration')
        selection.append(c)
    assert len({x['session'][:8] for x in selection})==8
    write(ROOT/'evidence/selected_windows.json',dict(dates=dates,selection=selection,
        selection_basis='One different acquisition date per scene; valid GNSS support and source isolation, never label/model score',
        unlabelled_data_not_added_to_frozen_split=True))
    plans=[];all_raw={};thumbnails=[]
    for number,c in enumerate(selection,1):
        key=f'{number:02d}';date=c['session'][:8];bag=Path(c['metadata']).parent
        meta=yaml.safe_load(Path(c['metadata']).read_text())['rosbag2_bagfile_information']
        start=c['start_ns'];end=c['end_ns'];center=start+round((c['gif_start_s']+2.5)*1e9)
        old=existing.get(key)
        if old and old.get('acquisition_date')==date and old['session']==c['session'] and Path(old['config']).parent.parent==ROOT/'config' and (ROOT/'evidence'/f'{key}_candidate.png').exists():
            previous_cfg=read(old['config']);old_raw=read(previous_cfg['raw_files_before'])
            if previous_cfg['start_ns']==start and previous_cfg['end_ns']==end and sha(previous_cfg['timestamp_index'])==old['index_sha256'] and all(stat(p)==s for p,s in old_raw.items()):
                plans.append(old);all_raw.update(old_raw);thumbnails.append((date,np.asarray(Image.open(ROOT/'evidence'/f'{key}_candidate.png').convert('RGB'))))
                print(json.dumps(dict(id=key,date=date,reused_verified_preparation=True)),flush=True)
                continue
        raw={str(Path(c['metadata'])):stat(c['metadata'])};arrays={kind:[] for kind in TOPICS};origin=None
        directory=ROOT/'config'/key;directory.mkdir(exist_ok=True)
        for fm in meta['files']:
            fstart=fm['starting_time']['nanoseconds_since_epoch'];fend=fstart+fm['duration']['nanoseconds']
            if fend<start-3_000_000_000 or fstart>end+1_000_000_000:continue
            path=bag/fm['path'];raw[str(path)]=stat(path);file_number=int(path.stem.rsplit('_',1)[1]);con=connect(path)
            topics={name:tid for tid,name in con.execute('SELECT id,name FROM topics')}
            for kind,topic in TOPICS.items():
                lo=start-3_000_000_000 if kind in ['gnss','imu'] else start
                hi=end+1_000_000_000 if kind in ['gnss','imu'] else end
                for mid,t,header in con.execute('SELECT id,timestamp,substr(data,5,8) FROM messages WHERE topic_id=? AND timestamp>=? AND timestamp<=? ORDER BY timestamp,id',(topics[topic],lo,hi)):
                    seconds,nanos=struct.unpack('<iI',header);arrays[kind].append((seconds*10**9+nanos,t,mid,file_number))
                    if kind=='gnss' and origin is None:
                        payload=con.execute('SELECT data FROM messages WHERE id=?',(mid,)).fetchone()[0];msg=deserialize_message(payload,GnssNav)
                        geo=[msg.latitude_deg,msg.longitude_deg,msg.ellipsoid_height_m]
                        if msg.source_time_valid and msg.position_type==4 and np.isfinite(geo).all():origin=geo
            con.close()
        assert origin is not None and all(arrays.values()),(key,{k:len(v) for k,v in arrays.items()})
        source=min(arrays['image'],key=lambda row:abs(row[1]-center));path=bag/f'rosbag2_{source[3]}.db3';con=connect(path)
        payload=con.execute('SELECT data FROM messages WHERE id=?',(source[2],)).fetchone()[0];con.close()
        image=decode_rgb(deserialize_message(payload,RosImage));h,w=image.shape[:2]
        assert (h,w)==(1240,1624),(key,h,w)
        infos=list(messages(bag,meta,'/camera/camera_info',source[1]-100_000_000,source[1]+100_000_000))
        info=None
        if infos:
            ci=deserialize_message(min(infos,key=lambda r:abs(r[2]-source[1]))[3],CameraInfo)
            info=dict(width=ci.width,height=ci.height,roi=dict(x_offset=ci.roi.x_offset,y_offset=ci.roi.y_offset,width=ci.roi.width,height=ci.roi.height))
            assert ci.width==w and ci.height==h
            assert ci.roi.width in [0,w] and ci.roi.height in [0,h] and ci.roi.x_offset==0 and ci.roi.y_offset==0
        roi=c.get('roi_bottom',h)
        roi_policy='Registered 1006 supervised ROI y<868' if date=='20261004' else ('Registered images full-frame ROI' if date=='20261007' else 'Unlabelled raw full-frame prediction from actual Image/CameraInfo dimensions; no supervision or accuracy claim')
        Image.fromarray(image).save(ROOT/'evidence'/f'{key}_candidate.png');thumbnails.append((date,image))
        data={}
        for kind,rows in arrays.items():
            a=np.array(sorted(rows,key=lambda row:row[1]),dtype=np.int64);prefix=TOPICS[kind].strip('/').replace('/','_')
            for j,field in enumerate(['header','recorder','id','file']):data[prefix+'_'+field]=a[:,j]
        index=directory/'source_timestamp_indexes.npz';np.savez_compressed(index,**data)
        raw_path=directory/'raw_files_before.json';write(raw_path,raw);all_raw.update(raw)
        title=f'{int(date[4:6])}月{int(date[6:8]):02d}日采集片段'
        cfg=copy.deepcopy(base);cfg.update(session=c['session'],bag=str(bag),start_ns=start,end_ns=end,
            duration_s=(end-start)/1e9,timestamp_index=str(index),roi_bottom=roi,source_scope='One of eight different dates; scoped raw replay for visualization only',
            split=c['split'],component=key,source_mode='ordered_offline_replay',runtime=str(ROOT/'runtime/bin/python'),
            engine=str(ROOT/'models/segformer_b0_fp16.engine'),ffmpeg=str(ROOT/'tools/ffmpeg/usr/bin/ffmpeg'),
            raw_files_before=str(raw_path),video_bounds_m=[-120,-120,120,120],scene_title=f'{key} {title}',
            scope_label=f'{label((start-c["bag_start_ns"])/1e9)}—{label((end-c["bag_start_ns"])/1e9)}',
            video_extent_source=dict(use='Fixed local display bounds, original GNSS/IMU poses only'),
            gif_start_s=c['gif_start_s'],gif_duration_s=5.,bag_start_ns=c['bag_start_ns'],
            acquisition_date=date,roi_policy=roi_policy,camera_info_evidence=info)
        cfg['navigation'].update(geodetic_origin=origin,origin_mode='configured',frame_id=f'harvest_enu_{date}_{key}',camera_roi_bottom=roi)
        config=directory/'run.json';write(config,cfg)
        gif_start=(start-c['bag_start_ns'])/1e9+c['gif_start_s']
        plan=dict(id=key,title=title,session=c['session'],acquisition_date=date,config=str(config),duration_s=cfg['duration_s'],
            gif_start_s=c['gif_start_s'],gif_duration_s=5.,source_scope_label=cfg['scope_label'],gif_source_range_s=[gif_start,gif_start+5],
            split=c['split'],roi_bottom=roi,roi_policy=roi_policy,camera_info=info,input_window_audit=c,
            index_sha256=sha(index),original_metadata_sha256=sha(c['metadata']),topic_counts={k:len(v) for k,v in arrays.items()},
            test_camera_or_cloud_payloads_read=False,selection_basis='Different acquisition dates, real navigation support, no model score selection')
        plans.append(plan);write(ROOT/'config/highlights.json',dict(scenes=plans,count=len(plans),dates=dates,duration_each_s=5.,
            split_manifest_sha256=sha(SPLIT/'split_manifest.json'),semantic_source='Frozen segformer_extended',
            unlabelled_samples_not_added_to_frozen_split=True))
        print(json.dumps(dict(id=key,date=date,topics=plan['topic_counts'],roi_bottom=roi,camera_info=info),ensure_ascii=False),flush=True)
    write(ROOT/'evidence/raw_files_before.json',all_raw)
    sheet=Image.new('RGB',(1280,1040),'#142030');draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    for i,(date,image) in enumerate(thumbnails):
        im=Image.fromarray(image);im.thumbnail((640,480));x=i%2*640;y=i//2*260
        im.thumbnail((640,235));sheet.paste(im,(x,y));draw.text((x+8,y+236),f'{i+1:02d}  {date}',fill='white',font=font)
    sheet.save(ROOT/'evidence/eight_dates_candidates.jpg',quality=95)


if __name__=='__main__':main()
