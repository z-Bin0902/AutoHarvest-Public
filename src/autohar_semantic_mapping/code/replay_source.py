"""Read-only raw CDR replay, at original receipt intervals, in an isolated ROS domain."""
from bindings import *
import argparse
import sqlite3
import struct
import time
from collections import Counter
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image,Imu,PointCloud2
from autohar_data_capture_interfaces.msg import GnssNav

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--duration',type=float,default=60.);parser.add_argument('--seg-only',action='store_true')
    args=parser.parse_args();cfg=read(ROOT/'config/run.json');out=Path(args.output)
    rows=[json.loads(l) for l in Path(cfg['messages']).read_text().splitlines()]
    end=cfg['start_ns']+round(args.duration*1e9)
    rows=[r for r in rows if r['stamp_ns']<=end+(1_000_000_000 if r['kind'] in ['imu','gnss'] else 0)]
    if args.seg_only:rows=[r for r in rows if r['kind']=='image']
    before=read(ROOT/'evidence/bag_stats_before.json')
    for p,s in before.items():assert stat(p)==s,p
    rclpy.init();node=Node('validation_raw_replay')
    types={'image':Image,'imu':Imu,'cloud':PointCloud2,'gnss':GnssNav}
    topics={'image':'/camera/image_raw','imu':'/imu/data','cloud':'/iv_points','gnss':'/gnss/nav'}
    kinds=set(r['kind'] for r in rows)
    pubs={k:node.create_publisher(types[k],topics[k],QoSProfile(depth=10000 if k=='imu' else 1000 if k=='gnss' else 64,
        reliability=ReliabilityPolicy.RELIABLE)) for k in kinds}
    deadline=time.monotonic()+20
    while not all(node.count_subscribers(topics[k])>=1 for k in kinds):
        if time.monotonic()>deadline:raise RuntimeError('Subscribers did not become ready')
        rclpy.spin_once(node,timeout_sec=.05)
    time.sleep(.5)
    connections={};records=[];counts=Counter();prepared=[];prepare_start=time.monotonic();checked_types=set()
    try:
        for row in rows:
            f=row['file']
            if f not in connections:
                con=sqlite3.connect((Path(cfg['bag'])/f).as_uri()+'?mode=ro&immutable=1',uri=True)
                con.execute('PRAGMA query_only=ON');con.execute('PRAGMA cache_size=-8192')
                connections[f]=(con,dict(con.execute('SELECT id,name FROM topics')))
            con,topic_ids=connections[f]
            read_start=time.monotonic_ns()
            value=con.execute('SELECT topic_id,timestamp,data FROM messages WHERE id=?',(row['message_id'],)).fetchone()
            assert value and topic_ids[value[0]]==row['topic'] and value[1]==row['record_ns']
            payload=value[2]
            assert payload[:2]==b'\x00\x01','Require little-endian CDR'
            sec,nsec=struct.unpack_from('<iI',payload,4)
            assert sec*10**9+nsec==row['stamp_ns']
            if row['kind'] not in checked_types:
                assert stamp(deserialize_message(payload,types[row['kind']]))==row['stamp_ns']
                checked_types.add(row['kind'])
            digest=hashlib.sha256(payload).hexdigest()
            ready=time.monotonic_ns()
            prepared.append((row,payload,digest,(ready-read_start)/1e6))
        prepare_s=time.monotonic()-prepare_start
        write(out/'replay_prefetch.json',dict(messages=len(prepared),bytes=sum(len(x[1]) for x in prepared),seconds=prepare_s,
            raw_cdr_unchanged=True,excluded_from_stream_timing=True))
        t0=time.monotonic_ns();record0=rows[0]['record_ns']
        for row,payload,digest,read_ms in prepared:
            target=t0+row['record_ns']-record0
            remaining=(target-time.monotonic_ns())/1e9
            if remaining>0:time.sleep(remaining)
            sent=time.monotonic_ns();pubs[row['kind']].publish(payload);done=time.monotonic_ns()
            records.append(dict(row,send_mono_ns=sent,publish_done_mono_ns=done,target_mono_ns=target,
                source_read_decode_ms=read_ms,source_cdr_sha256=digest))
            counts[row['kind']]+=1
        time.sleep(.3)
    finally:
        for con,_ in connections.values():con.close()
        node.destroy_node();rclpy.try_shutdown()
    with (out/'playback.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    write(out/'playback_summary.json',dict(counts=dict(counts),source_record_span_s=(rows[-1]['record_ns']-record0)/1e9,
        requested_camera_duration_s=args.duration,wall_publish_span_s=(records[-1]['publish_done_mono_ns']-records[0]['send_mono_ns'])/1e9,
        original_receipt_intervals=True,source_headers_unchanged=True,playback_rate=1.,prefetch_seconds=prepare_s,
        source_stat_unchanged=all(stat(p)==s for p,s in before.items()),all_payloads_from_allowlist=True))
    print(json.dumps(dict(complete=True,counts=dict(counts)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
