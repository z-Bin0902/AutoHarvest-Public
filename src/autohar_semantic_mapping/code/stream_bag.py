"""Bounded raw-CDR original-bag replay; scaled wall intervals, unchanged source timestamps."""
from bindings import *
from bag_index import TOPICS
from replay_readiness import await_consumers
from playback_timing import playback_rate, target_ns, wait_until
import argparse
import queue
import signal
from raw_source import verified_payloads
import threading
import time
from collections import Counter
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.duration import Duration
from sensor_msgs.msg import Image, Imu, PointCloud2
from autohar_data_capture_interfaces.msg import GnssNav
from rosgraph_msgs.msg import Clock
from std_msgs.msg import UInt64MultiArray


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();cfg=read(args.config);out=Path(args.output)
    rate=playback_rate(cfg.get('playback_rate',1.0))
    kinds=list(TOPICS);chunks=[]
    dtype=[('record','<i8'),('storage_record','<i8'),('stamp','<i8'),('id','<i8'),('file','<i4'),('kind','i1')]
    start=cfg['start_ns']+round(cfg['source_start_offset_s']*1e9)
    end=(start+round(cfg['source_duration_limit_s']*1e9)
         if cfg['source_duration_limit_s'] is not None else 2**63-1)
    with np.load(cfg['timestamp_index'],allow_pickle=False) as z:
        for n,kind in enumerate(kinds):
            prefix=TOPICS[kind].strip('/').replace('/','_');records=z[prefix+'_recorder']
            lo=start-3_000_000_000 if kind in ('imu','gnss') and cfg['source_duration_limit_s'] is not None else start
            hi=end+1_000_000_000 if kind in ('imu','gnss') and cfg['source_duration_limit_s'] is not None else end
            selected=(records>=lo)&(records<=hi)
            a=np.empty(int(selected.sum()),dtype=dtype)
            for target,source in [('record','recorder'),('stamp','header'),('id','id'),('file','file')]:
                a[target]=z[prefix+'_'+source][selected]
            stored=prefix+'_storage_recorder'
            a['storage_record']=z[stored][selected] if stored in z.files else a['record']
            a['kind']=n;chunks.append(a)
    rows=np.concatenate(chunks);rows.sort(order=['record','file','id'])
    if not len(rows):raise RuntimeError('No original messages in selected range')
    if cfg.get('realtime_load'):
        if os.environ.get('AUTOHAR_RECORDED_LOAD') != '1' or os.environ.get('ROS_LOCALHOST_ONLY') != '1' or rate != 1.:
            raise ValueError('Independent source requires explicit localhost-only isolated 1x replay')
        from parallel_replay import replay
        return replay(cfg, out, rows, kinds)
    expected=Counter(kinds[int(k)] for k in rows['kind'])
    capacity=len(rows) if cfg['source_duration_limit_s'] is not None and cfg['source_duration_limit_s']<=60 else 8000
    pending=queue.Queue(maxsize=capacity);finish=threading.Event();errors=[];eof=threading.Event()
    prepared=[0];bytes_loaded=[0]
    def prepare():
        try:
            for item in verified_payloads(cfg['bag'], rows, kinds, finish):
                while not finish.is_set():
                    try:pending.put(item,timeout=.1);break
                    except queue.Full:pass
                prepared[0]+=1;bytes_loaded[0]+=len(item[1])
        except BaseException:errors.append(__import__('traceback').format_exc())
        finally:
            eof.set()
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    rclpy.init();node=Node('original_raw_bag_player')
    types={'image':Image,'cloud':PointCloud2,'imu':Imu,'gnss':GnssNav}
    pubs={k:node.create_publisher(types[k],TOPICS[k],QoSProfile(depth=10000 if k=='imu' else 1000 if k=='gnss' else 64,
                  reliability=ReliabilityPolicy.RELIABLE)) for k in kinds}
    clock_pub=node.create_publisher(Clock,'/clock',QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    navigation_received=Counter();flow_wait_s=0.;flow_waits=0;peak_nav_pending=0
    performance=Counter()
    def nav_ack(msg):
        began=time.monotonic_ns()
        if len(msg.data)!=2:raise ValueError('Invalid navigation receipt counters')
        for k,v in zip(('imu','gnss'),msg.data):navigation_received[k]=max(navigation_received[k],v)
        performance.update(ack_count=1,ack_counter_bytes=16,ack_parse_ns=time.monotonic_ns()-began)
    node.create_subscription(UInt64MultiArray,'/semantic_navigation/receipt',nav_ack,
        QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    nav_pending_limit=200
    reader=threading.Thread(target=prepare,name='bounded-bag-reader',daemon=True)
    counts=Counter();first_send=None;last_send=None;last_record=None;completed=False;max_lag=0.;underflows=0;acknowledged={}
    ledger=(out/'source_messages.csv').open('w');ledger.write('kind,file,id,stamp_ns,record_ns,send_mono_ns,cdr_sha256\n')
    try:
        reader.start();prefetch_start=time.monotonic()
        required=len(rows) if capacity==len(rows) else min(4000,len(rows))
        while pending.qsize()<required and not eof.is_set():
            if errors:raise RuntimeError(errors[0])
            time.sleep(.05)
        prefetch_s=time.monotonic()-prefetch_start
        endpoints = await_consumers(
            node, pubs, TOPICS, bool(cfg.get('record_runtime_topics')),
            lambda: [navigation_received[k] for k in ('imu', 'gnss')] if performance['ack_count'] else None,
            rclpy.spin_once)
        write(out/'endpoint_readiness.json', endpoints)
        if not endpoints['ready']:
            raise RuntimeError('Source clock withheld: ' + ' | '.join(endpoints['reasons']))
        write(out/'player_ready.json',dict(expected=dict(expected),prefetch_seconds=prefetch_s,
              buffer_messages=pending.qsize(),buffer_limit_messages=capacity,reads_original_cdr=True,
              prefetch_excluded_from_stream_timing=True,playback_rate=rate))
        origin=time.monotonic_ns();record0=int(rows[0]['record']);last_clock=0;last_ack_poll=0
        write(out/'player_wall_origin.json',dict(mono_ns=origin,record_ns=record0,rate=rate))
        while not (eof.is_set() and pending.empty()):
            if errors:raise RuntimeError(errors[0])
            try:row,payload,digest=pending.get(timeout=.1)
            except queue.Empty:underflows+=1;continue
            target=target_ns(origin,int(row['record']),record0,rate)
            wait_began=time.monotonic_ns();wait_until(target)
            performance['schedule_wait_ns']+=time.monotonic_ns()-wait_began
            # Service receipt updates while pacing normally, not only after
            # reaching the guard. Otherwise a stale local count creates false backlog.
            if time.monotonic_ns()-last_ack_poll>=20_000_000:
                poll_began=time.monotonic_ns();rclpy.spin_once(node,timeout_sec=0.)
                last_ack_poll=time.monotonic_ns()
                performance.update(ack_poll_count=1,ack_poll_ns=last_ack_poll-poll_began)
            # DDS acknowledgement does not mean the ROS callback consumed a
            # sample. Bound unconsumed navigation input before publishing more.
            if sum(counts[k]-navigation_received[k] for k in ('imu','gnss'))>=nav_pending_limit:
                waited=time.monotonic();deadline=waited+15;flow_waits+=1
                while sum(counts[k]-navigation_received[k] for k in ('imu','gnss'))>=nav_pending_limit:
                    spin_began=time.monotonic_ns();rclpy.spin_once(node,timeout_sec=.01)
                    performance['ack_spin_ns']+=time.monotonic_ns()-spin_began
                    if time.monotonic()>deadline:raise RuntimeError('Navigation receipt stalled; replay stopped before losing more input')
                flow_wait_s+=time.monotonic()-waited
            sent=time.monotonic_ns();kind=kinds[int(row['kind'])]
            pubs[kind].publish(payload);counts[kind]+=1
            performance[kind+'_publish_ns']+=time.monotonic_ns()-sent
            peak_nav_pending=max(peak_nav_pending,sum(counts[k]-navigation_received[k] for k in ('imu','gnss')))
            if first_send is None:first_send=sent
            last_send=sent;last_record=int(row['record']);max_lag=max(max_lag,(sent-target)/1e6)
            ledger.write(f'{kind},{int(row["file"])},{int(row["id"])},{int(row["stamp"])},{int(row["record"])},{sent},{digest}\n')
            if sent-last_clock>10_000_000:
                c=Clock();c.clock.sec=last_record//10**9;c.clock.nanosec=last_record%10**9;clock_pub.publish(c);last_clock=sent
        # publish() only enqueues; keep writers alive until reliable readers
        # acknowledge the final raw samples. Never destroy writers after .3 s.
        for kind,publisher in pubs.items():
            acknowledged[kind]=bool(publisher.wait_for_all_acked(Duration(seconds=30)))
            if not acknowledged[kind]:raise RuntimeError('Reliable source delivery did not drain: '+kind)
        # Keep raw writers alive until all navigation callbacks have received
        # their original samples, not merely until middleware acknowledgement.
        deadline=time.monotonic()+30
        while any(navigation_received[k]!=counts[k] for k in ('imu','gnss')):
            rclpy.spin_once(node,timeout_sec=.02)
            if time.monotonic()>deadline:raise RuntimeError('Navigation receipt incomplete; original source writers cannot be declared drained')
        completed=not errors
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        errors.append('Replay interrupted')
    except Exception as exc:
        errors.append(str(exc))
    finally:
        finish.set()
        if reader.is_alive():reader.join(timeout=10)
        ledger.close();node.destroy_node();rclpy.try_shutdown()
        write(out/'playback_summary.json',dict(completed=completed,counts=dict(counts),expected_counts=dict(expected),
             all_selected_published=dict(counts)==dict(expected),first_record_ns=int(rows[0]['record']),last_record_ns=last_record,
             source_record_span_s=None if last_record is None else (last_record-int(rows[0]['record']))/1e9,
             wall_publish_span_s=None if first_send is None else (last_send-first_send)/1e9,
             maximum_publish_lag_ms=max_lag,buffer_underflows=underflows,buffer_limit_messages=capacity,
             original_receipt_intervals=(rate==1.0),source_receipt_timestamps_unchanged=True,
             replay_time_basis='indexed_recorder_intervals',
             timeline_proves_live_subscriber_arrival=False,
             wall_interval_rule='(record_ns-first_record_ns)/playback_rate',
             source_headers_unchanged=True,source_clock_unchanged=True,playback_rate=rate,
              clock_policy='last_published_record',
              source_flow_control=True,
             expected_publish_span_s=(int(rows[-1]['record'])-int(rows[0]['record']))/1e9/rate,
             achieved_playback_rate=None if first_send is None or last_send==first_send else (last_record-int(rows[0]['record']))/(last_send-first_send),
             errors=errors,
             reliable_delivery_acknowledged=acknowledged,navigation_received=dict(navigation_received),
             navigation_callbacks_complete=all(navigation_received[k]==counts[k] for k in ('imu','gnss')),
             navigation_inflight_limit=nav_pending_limit,navigation_inflight_peak=peak_nav_pending,
             flow_control_waits=flow_waits,flow_control_wait_s=flow_wait_s,performance=dict(performance)))
    if errors:raise RuntimeError(errors[0])


if __name__=='__main__':main()
