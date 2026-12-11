"""Check exported originals against raw payloads and all eight media contracts."""
from bindings import *
import sqlite3,subprocess,datetime
import numpy as np
from PIL import Image
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image as RosImage
from autohar_segformer.images import decode_rgb


def main():
    plans=read(ROOT/'config/highlights.json')['scenes'];results=[]
    dates=[p['acquisition_date'] for p in plans]
    sessions=[p['session'] for p in plans]
    assert len(plans)==8 and len(set(dates))==8 and len(set(sessions))==8
    assert all(p['session'].startswith(p['acquisition_date']) for p in plans)
    for plan in plans:
        key=plan['id'];out=ROOT/'results'/key;cfg=read(out/'run_config.json')
        source=read(out/'representative_source.json');camera=source['camera']
        path=Path(cfg['bag'])/f'rosbag2_{camera["file"]}.db3'
        con=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True);con.execute('PRAGMA query_only=ON')
        record,payload=con.execute('SELECT timestamp,data FROM messages WHERE id=?',(camera['id'],)).fetchone();con.close()
        assert record==camera['record_ns'] and hashlib.sha256(payload).hexdigest()==camera['cdr_sha256']
        original_record_date=datetime.datetime.fromtimestamp(record/1e9,tz=datetime.timezone.utc).strftime('%Y%m%d')
        assert original_record_date==plan['acquisition_date'],(key,original_record_date,plan['acquisition_date'])
        rgb=decode_rgb(deserialize_message(payload,RosImage))
        exported=np.asarray(Image.open(out/'original.png').convert('RGB'));assert np.array_equal(rgb,exported)
        with np.load(out/'prediction_labels.npz',allow_pickle=False) as m:
            labels=m['semantic'];assert labels.shape==rgb.shape[:2]
            assert set(np.unique(labels)).issubset({0,1,2,3,65535})
            assert np.all(labels[cfg['roi_bottom']:]==65535)
            palette=np.asarray(COLORS,np.uint8);color=palette[np.where(labels==65535,4,labels)]
            assert np.array_equal(color,np.asarray(Image.open(out/'segmentation.png').convert('RGB')))
            assert str(m['model_id'])==cfg['model_id']
        composite=np.asarray(Image.open(out/'representative.png').convert('RGB'))
        assert np.array_equal(composite[80:752,540:1590],np.asarray(Image.open(out/'current_map.png').convert('RGB')))
        assert plan['gif_source_range_s'][0]<=source['snapshot_source_time_s']<=plan['gif_source_range_s'][1]
        assert source['map_stamp_ns'] is not None and source['map_stamp_ns']<=camera['stamp_ns']
        probe=json.loads(subprocess.check_output([str(ROOT/'tools/ffmpeg/usr/bin/ffprobe'),'-v','error',
            '-show_streams','-show_format','-of','json',str(out/f'scene_{key}.mp4')],text=True))
        assert abs(float(probe['format']['duration'])-5)<.001
        stream=next(s for s in probe['streams'] if s['codec_type']=='video')
        assert int(stream['nb_frames'])==50 and [stream['width'],stream['height']]==[1600,900]
        verified=read(out/'gif_verification.json');assert verified['gif_duration_ms']==5000
        assert read(out/'verification.json')['raw_files_unchanged']
        assert cfg['acquisition_date']==plan['acquisition_date'] and cfg['session']==plan['session']
        results.append(dict(id=key,acquisition_date=plan['acquisition_date'],original_record_date_utc=original_record_date,session=plan['session'],original_pixels_exactly_match_raw=True,roi_and_encoding_passed=True,
            model_id=cfg['model_id'],map_and_camera_snapshot_consistent=True,mp4_duration_s=5,
            gif_duration_ms=5000,source=source))
    assert len(results)==8
    write(ROOT/'results/gallery_verification.json',dict(passed=True,scenes=results,count=8,
        distinct_acquisition_dates=dates,distinct_recordings=8,
        evaluation_metrics_computed=False,original_inputs_opened_read_only=True))
    print(json.dumps(dict(passed=True,count=len(results),all_originals_exact=True,every_gif_5_seconds=True)))


if __name__=='__main__':main()
