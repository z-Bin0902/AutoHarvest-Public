"""Independent source processes share one recorder-time origin in full-load replay."""
import csv
import heapq
import multiprocessing
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import UInt64MultiArray

from bag_index import TOPICS
from bindings import read, write
from playback_timing import wait_until
from raw_source import verified_payloads
from replay_readiness import await_consumers


def publish_lane(kind, kinds, rows, bag, out, record0, clock, start, stop, status):
    from sensor_msgs.msg import Image, Imu, PointCloud2
    from autohar_data_capture_interfaces.msg import GnssNav
    types = dict(image=Image, cloud=PointCloud2, imu=Imu, gnss=GnssNav)
    capacity = dict(image=16, cloud=32, imu=1024, gnss=32)[kind]
    batch = dict(image=4, cloud=12, imu=768, gnss=128)[kind]
    pending = queue.Queue(maxsize=capacity)
    eof = threading.Event()
    reader_errors = []
    def prepare():
        try:
            for item in verified_payloads(bag, rows, kinds, stop, batch):
                while not stop.is_set():
                    try:
                        pending.put(item, timeout=.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            reader_errors.append(str(exc))
        finally:
            eof.set()

    rclpy.init(args=[])
    node = Node('replay_source_'+kind)
    writer = node.create_publisher(types[kind], TOPICS[kind], QoSProfile(
        depth={'imu':10000,'gnss':1000}.get(kind,64), reliability=ReliabilityPolicy.RELIABLE))
    reader = threading.Thread(target=prepare, daemon=True)
    reader.start()
    sent = 0
    lags, durations = [], []
    first = last = None
    error = None
    try:
        while not start.is_set() and not stop.is_set():
            if reader_errors:
                raise RuntimeError(reader_errors[0])
            if pending.qsize() >= min(capacity, len(rows)) or eof.is_set():
                status.prefetched.set()
            status.matched.value = writer.get_subscription_count()
            start.wait(.02)
        with (out/('source_'+kind+'.csv')).open('x',newline='') as handle:
            ledger = csv.writer(handle)
            while not stop.is_set() and sent < len(rows):
                try:
                    row, payload, digest = pending.get(timeout=.05)
                except queue.Empty:
                    if eof.is_set():
                        raise RuntimeError(reader_errors[0] if reader_errors else 'Input ended early')
                    continue
                target = clock.value + int(row['record']) - record0
                wait_until(target)
                if stop.is_set():
                    break
                before = time.monotonic_ns()
                writer.publish(payload)
                after = time.monotonic_ns()
                first = before if first is None else first
                last = before
                sent += 1
                status.sent.value = sent
                lags.append((before-target)/1e6)
                durations.append((after-before)/1e6)
                ledger.writerow((kind,int(row['file']),int(row['id']),int(row['stamp']),int(row['record']),
                                 before,digest,after))
        if not stop.is_set():
            if not writer.wait_for_all_acked(Duration(seconds=30)):
                raise RuntimeError('DDS acknowledgement timeout')
            status.drained.set()
            stop.wait()
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        stop.set()
    finally:
        reader.join(timeout=2)
        write(out/('source_'+kind+'.json'),dict(sent=sent, first=first, last=last, error=error,
            queue_limit=capacity, acknowledged=status.drained.is_set(),
            maximum_lag_ms=max(lags,default=0), p95_lag_ms=float(np.percentile(lags,95)) if lags else None,
            maximum_publish_call_ms=max(durations,default=0)))
        node.destroy_node()
        rclpy.try_shutdown()


class MatchCount:
    def __init__(self, shared):
        self.shared = shared

    def get_subscription_count(self):
        return self.shared.value


def replay(cfg, out, rows, kinds):
    ctx = multiprocessing.get_context('spawn')
    start, stop, clock = ctx.Event(), ctx.Event(), ctx.Value('q', 0)
    record0, record1 = int(rows['record'][0]), int(rows['record'][-1])
    span = (record1-record0)/1e9
    workers, status, expected = {}, {}, {}
    receipts = None
    def receipt(msg):
        nonlocal receipts
        if len(msg.data) != 2 or receipts and any(n<o for n,o in zip(msg.data,receipts)):
            raise RuntimeError('Invalid or restarted navigation receipt source')
        receipts = list(msg.data)

    rclpy.init(args=[])
    node = Node('original_raw_bag_player')
    node.create_subscription(UInt64MultiArray,'/semantic_navigation/receipt',receipt,
                             QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    errors = []
    completed = False
    peak_pending = 0
    try:
        before = time.monotonic()
        for index,kind in enumerate(kinds):
            part = rows[rows['kind']==index]
            expected[kind] = len(part)
            status[kind] = SimpleNamespace(prefetched=ctx.Event(), drained=ctx.Event(),
                                            matched=ctx.Value('i',0), sent=ctx.Value('q',0))
            worker = ctx.Process(name='source-'+kind,target=publish_lane,
                args=(kind,kinds,part,cfg['bag'],out,record0,clock,start,stop,status[kind]))
            worker.start()
            workers[kind] = worker
        def check_children():
            failed = [f'{k}={p.exitcode}' for k,p in workers.items() if p.exitcode is not None]
            if failed or stop.is_set():
                raise RuntimeError('Raw source worker exited: '+', '.join(failed))
        while not all(s.prefetched.is_set() for s in status.values()):
            check_children()
            if time.monotonic()-before > 60:
                raise RuntimeError('Raw source prefetch timed out')
            rclpy.spin_once(node,timeout_sec=.02)
        endpoints = await_consumers(node,{k:MatchCount(s.matched) for k,s in status.items()},
            TOPICS,bool(cfg.get('record_runtime_topics')),lambda:receipts,rclpy.spin_once)
        write(out/'endpoint_readiness.json',endpoints)
        if not endpoints['ready']:
            raise RuntimeError('Source clock withheld: '+' | '.join(endpoints['reasons']))
        check_children()
        write(out/'player_ready.json',dict(expected=expected,prefetch_seconds=time.monotonic()-before,
            reads_original_cdr=True, prefetch_excluded_from_stream_timing=True, playback_rate=1.,
            independent_publishers=list(kinds)))
        clock.value = time.monotonic_ns()+20_000_000
        write(out/'player_wall_origin.json',dict(mono_ns=clock.value,record_ns=record0,rate=1.))
        start.set()
        deadline = time.monotonic()+span+60
        while True:
            check_children()
            rclpy.spin_once(node,timeout_sec=.01)
            if receipts:
                peak_pending=max(peak_pending,sum(status[k].sent.value for k in ('imu','gnss'))-sum(receipts))
            if all(s.drained.is_set() for s in status.values()) and receipts == [expected['imu'],expected['gnss']]:
                completed = True
                break
            if time.monotonic()>deadline:
                raise RuntimeError('Raw source or navigation callback drain timed out')
    except BaseException as exc:
        errors.append(str(exc) or type(exc).__name__)
    finally:
        stop.set()
        start.set()
        for k,p in workers.items():
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join(5)
                errors.append(k+' required termination')
        node.destroy_node()
        rclpy.try_shutdown()
    metrics = {}
    for k in workers:
        path = out/('source_'+k+'.json')
        if path.is_file():
            metrics[k] = read(path)
            if metrics[k]['error']:
                errors.append(k+': '+metrics[k]['error'])
        else:
            errors.append(k+' produced no final receipt')
    from contextlib import ExitStack
    with ExitStack() as stack:
        streams = [csv.reader(stack.enter_context((out/('source_'+k+'.csv')).open()))
                   for k in workers if (out/('source_'+k+'.csv')).is_file()]
        with (out/'source_messages.csv').open('x', newline='') as merged:
            ledger=csv.writer(merged)
            ledger.writerow(('kind','file','id','stamp_ns','record_ns','send_mono_ns','cdr_sha256','send_return_mono_ns'))
            ledger.writerows(heapq.merge(*streams,key=lambda line:int(line[5])))
    counts = {k:v['sent'] for k,v in metrics.items()}
    first = min((v['first'] for v in metrics.values() if v['first'] is not None),default=0)
    last = max((v['last'] or 0 for v in metrics.values()),default=0)
    wall = (last-first)/1e9
    write(out/'playback_summary.json',dict(completed=completed and not errors,errors=errors,counts=counts,
        expected_counts=expected,all_selected_published=counts==expected,first_record_ns=record0,last_record_ns=record1,
        source_record_span_s=span,wall_publish_span_s=wall,expected_publish_span_s=span,
        achieved_playback_rate=span/wall if wall else 0.,maximum_publish_lag_ms=max(
            (v['maximum_lag_ms'] for v in metrics.values()),default=0),source_headers_unchanged=True,
        original_receipt_intervals=True,source_receipt_timestamps_unchanged=True,
        replay_time_basis='indexed_recorder_intervals',timeline_proves_live_subscriber_arrival=False,
        source_clock_unchanged=False,playback_rate=1.,clock_policy='independent_wall_time',source_flow_control=False,
        navigation_received=dict(zip(('imu','gnss'),receipts or ())),navigation_callbacks_complete=
            receipts==[expected.get('imu'),expected.get('gnss')],navigation_inflight_peak=peak_pending,
        reliable_delivery_acknowledged={k:v['acknowledged'] for k,v in metrics.items()},publishers=metrics))
    if errors:
        raise RuntimeError(' | '.join(errors))
