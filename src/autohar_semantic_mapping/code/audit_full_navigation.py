"""CPU-only full-session regression; no camera/cloud payload or inference."""
from bindings import *
import csv,time
from collections import Counter
from offline_video import indexed_rows,Reader
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from autohar_data_capture_interfaces.msg import GnssNav
from navigation_v4 import NavigationMap

def main():
    cfg=read(ROOT/'config/run.json');out=ROOT/'results/full37_navigation_only';out.mkdir(exist_ok=False)
    rows,kinds,start,end=indexed_rows(cfg)
    import numpy as np
    rows=rows[np.isin(rows['kind'],[kinds.index('imu'),kinds.index('gnss')])]
    reader=Reader(cfg,rows,kinds);nav=NavigationMap(cfg['navigation'],'fused',out/'navigation',start)
    old=Path('/home/router/Data/semantic_mapping_video_20261027T124205Z/results/full_37min/source_messages.csv')
    f=old.open();reference=(r for r in csv.DictReader(f) if r['kind'] in ['imu','gnss'])
    counts=Counter();begin=time.monotonic();tick=begin;verified=0
    try:
        for row,payload,digest in reader:
            kind=kinds[int(row['kind'])];r=next(reference)
            assert r['kind']==kind and r['cdr_sha256']==digest
            for a,b in [('id','id'),('file','file'),('stamp_ns','stamp'),('record_ns','record')]:assert int(r[a])==int(row[b])
            verified+=1;counts[kind]+=1
            msg=deserialize_message(payload,Imu if kind=='imu' else GnssNav);nav.push(kind,msg,int(row['record']))
            if time.monotonic()-tick>10:
                tick=time.monotonic();progress=dict(source_s=(int(row['record'])-start)*1e-9,wall_s=tick-begin,counts=dict(counts),navigation=nav.counts)
                write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        assert next(reference,None) is None
        nav.finish();nav.save(dict(all_original_navigation_messages_verified=True));nav.close()
    finally:reader.close();f.close()
    quality=Counter();first_blocked_join=None;last_ready=None
    with (out/'navigation/pose_quality.jsonl').open() as f:
        for line in f:
            q=json.loads(line);quality[q['reason']]+=1
            if q['map_eligible']:last_ready=q['stamp_ns']
            if q['reason']=='rejoin_refused_new_map_required' and first_blocked_join is None:first_blocked_join=q['stamp_ns']
    result=dict(completed=True,source_duration_s=(end-start)*1e-9,wall_s=time.monotonic()-begin,processed=dict(counts),
        verified_original_cdr_messages=verified,counts=nav.counts,quality_states=dict(quality),
        first_blocked_join_source_s=None if first_blocked_join is None else (first_blocked_join-start)*1e-9,
        last_ready_source_s=None if last_ready is None else (last_ready-start)*1e-9,
        camera_and_cloud_payload_read=False,gpu_inference=False,full_semantic_map_generated=False)
    write(out/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
