"""Full shadow-mode simulation from the original recording.

raw bag (read-only) -> IMU+GNSS ESKF v4 -> TensorRT SegFormer-B0 (every image) -> native semantic map
(5 Hz source schedule) -> planning grid -> behaviour planner -> dual-track controller -> virtual command.

The perception/localisation/mapping cores are the measured-vehicle replay modules, imported read-only.
Decisions run at 10 Hz on the receipt clock and only see inputs available by then (see sim_core.py).
No ROS publisher, CAN socket or vehicle interface is opened.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_paths import ROOT as SIM_ROOT, load_config  # noqa: E402
CFG = load_config()
sys.path.insert(0, str(Path(CFG['base_root']) / 'code'))
sys.path.insert(0, str(HERE))

from offline_video import Reader, indexed_rows  # noqa: E402  (read-only reuse; also loads bindings)
from bindings import ROOT as BASE_ROOT, read, write, sha, stat, COLORS  # noqa: E402
from collections import OrderedDict, Counter, deque  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from types import SimpleNamespace  # noqa: E402
import hashlib  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import resource  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2  # noqa: E402
from autohar_data_capture_interfaces.msg import GnssNav  # noqa: E402
from autohar_segformer.images import decode_rgb  # noqa: E402
from pkg_harvester_localization.camera_color import CameraColorizer  # noqa: E402
from pkg_harvester_localization.harvest_geometry import PoseSupportError  # noqa: E402
from navigation_v4 import NavigationMap  # noqa: E402
from incremental_node import LiveMap as GeometryCore  # noqa: E402
from native_map import NativeMap  # noqa: E402
from semantic_core import Observation  # noqa: E402
from probability_contract import sampled_probabilities  # noqa: E402
from rigid_reference import reference_state  # noqa: E402
from raw_messages import LazyMessage  # noqa: E402
from trt_predictor import TensorRTPredictor  # noqa: E402
from resource_guard import check  # noqa: E402
from sim_core import SimCore  # noqa: E402
from sim_render import SimRenderer, CAM  # noqa: E402
from summary import summarize  # noqa: E402

PALETTE = np.array(COLORS, np.uint8)


class PoseTap:
    """Records every fused pose / quality verdict with the receipt time it became available."""
    def __init__(self, nav, core):
        self.nav = nav
        self.core = core
        self.last_pose = -1
        self.last_quality = -1

    def __call__(self, record):
        new = []
        for row in reversed(self.nav.poses):
            if row[0] <= self.last_pose:
                break
            new.append(row)
        for t, chain, p, q in reversed(new):
            self.core.add_pose(t, chain, p, q, record)
            self.last_pose = t
        pq = getattr(self.nav, 'pose_quality', None)
        if pq:
            newq = []
            for t in reversed(pq):
                if t <= self.last_quality:
                    break
                newq.append(t)
            for t in reversed(newq):
                q = pq[t]
                self.core.add_quality(t, q.get('map_eligible', False), q.get('reason', ''))
                self.last_quality = t


def display_images(rgb, boxed, roi_bottom):
    h, w = rgb.shape[:2]
    scale = min(512 / h, 512 / w)
    rh, rw = round(h * scale), round(w * scale)
    top, left = (512 - rh) // 2, (512 - rw) // 2
    restored = cv2.resize(boxed[top:top + rh, left:left + rw], CAM, interpolation=cv2.INTER_LINEAR)
    labels = restored.argmax(2).astype(np.uint8)
    source_y = (np.arange(CAM[1]) + .5) * h / CAM[1] - .5
    labels[source_y >= roi_bottom] = 4
    raw = cv2.resize(rgb, CAM, interpolation=cv2.INTER_AREA)
    return raw, cv2.addWeighted(raw, .52, PALETTE[labels], .48, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--start-offset', type=float, default=0.)
    ap.add_argument('--duration', type=float)
    ap.add_argument('--snapshots', default='')
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'deltas').mkdir()
    cfg = read(CFG['base_config'])
    rows, kinds, start, end = indexed_rows(cfg, args.start_offset, args.duration)
    cfg.update(start_ns=start, end_ns=end, duration_s=(end - start) / 1e9, source_start_offset_s=args.start_offset)
    cfg['navigation_variant'] = 'v4_quality_gate'
    cfg['navigation']['quality_gate_enabled'] = True
    write(out / 'run_config.json', cfg)
    write(out / 'sim_config.json', CFG)
    write(out / 'resource_before.json', check())
    write(out / 'runtime_manifest.json', dict(
        sim_files={str(p.relative_to(SIM_ROOT)): sha(p) for folder in ['code', 'config']
                   for p in (SIM_ROOT / folder).rglob('*') if p.is_file() and not p.name.startswith('.')},
        reused_read_only={str(p.relative_to(BASE_ROOT)): sha(p) for p in (BASE_ROOT / 'code').glob('*.py')},
        native_library_sha256=sha(BASE_ROOT / 'lib/libmap_native.so'), engine_sha256=sha(cfg['engine']),
        timestamp_index_sha256=sha(Path(cfg['timestamp_index'])), raw_inputs_opened_read_only=True))
    raw_before = read(cfg.get('raw_files_before', BASE_ROOT / 'evidence/raw_files_before.json'))

    def unchanged():
        return all(all(stat(p)[k] == v[k] for k in ['size', 'mtime_ns', 'inode']) for p, v in raw_before.items())
    assert unchanged(), 'Original bag attributes changed'
    assert read(BASE_ROOT / 'evidence/engine_validation.json')['passed']
    cv2.setNumThreads(1)
    begin = time.monotonic()
    predictor = TensorRTPredictor(cfg)
    write(out / 'model.json', predictor.info)
    warmup_s = time.monotonic() - begin
    nav = NavigationMap(cfg['navigation'], 'fused', out / 'navigation', session_start_ns=start)
    native = NativeMap(cfg)
    camera = CameraColorizer(cfg['navigation'], projection=cfg['projection'])
    geo = SimpleNamespace(nav=nav, navcfg=cfg['navigation'], camera=camera, clouds=OrderedDict(),
                          nav_lock=threading.Lock(), cache_lock=threading.Lock())
    b = cfg['video_bounds_m']
    bounds = [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20]
    snaps = [float(x) for x in args.snapshots.split(',') if x.strip()]
    renderer = SimRenderer(CFG, cfg, out, encode=True, snapshot_times=snaps)
    core = SimCore(CFG, cfg['navigation'], start, bounds, reference_state, out, renderer)
    renderer.attach(core)
    tap = PoseTap(nav, core)
    reader = Reader(cfg, rows, kinds)
    inference = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frozen-segformer')

    def infer(msg):
        rgb = decode_rgb(msg)
        boxed, timing = predictor.predict(rgb)
        return rgb, boxed, timing
    counts = Counter()
    expected = Counter(kinds[int(k)] for k in rows['kind'])
    reasons = Counter()
    sources = {}
    pending = deque()
    shown = deque(maxlen=24)
    period = int(1e9 / CFG['tick_hz'])
    state = dict(next_tick=start, last_bucket=-1, segmented=0, attempted=0, accepted=0, chunk=0)
    delta_arrays, delta_frames = [], []
    failure = None
    completed = False
    last_record = start
    last_guard = last_progress = 0.
    frames = (out / 'frames.jsonl').open('w')

    def flush_deltas():
        if not delta_arrays:
            return
        np.savez_compressed(out / 'deltas' / ('%05d.npz' % state['chunk']), records=np.concatenate(delta_arrays),
                            stamps=np.array([x[0] for x in delta_frames], np.int64),
                            counts=np.array([x[1] for x in delta_frames], np.int32),
                            available_ns=np.array([x[2] for x in delta_frames], np.int64))
        delta_arrays.clear()
        delta_frames.clear()
        state['chunk'] += 1

    def process_image(item):
        t, record, future, source = item
        rgb, boxed, timing = future.result()
        state['segmented'] += 1
        bucket = (t - start) // round(1e9 / cfg['map_rate_hz'])
        reason, mapped, map_ms, avail = 'source_time_5hz_schedule', False, None, None
        if bucket > state['last_bucket']:
            state['attempted'] += 1
            state['last_bucket'] = bucket
            started = time.monotonic_ns()
            try:
                g = GeometryCore.geometry_for(geo, t)
                s = g['sources']
                uv = np.column_stack([s['u'], s['v']])
                prob = sampled_probabilities(boxed, uv, original_shape=rgb.shape[:2])
                source_map = dict(camera_stamp_ns=t, lidar_stamp_ns=g['cloud_stamp'], roi_bottom=cfg['roi_bottom'],
                                  image_source=source, cloud_source=sources[('cloud', g['cloud_stamp'])],
                                  source_time_domain='original source headers and original per-point timestamps',
                                  pose_quality=g['pose_quality'])
                obs = Observation(packet_id=f'{cfg["session"]}/{t}/{g["cloud_stamp"]}', timestamp_ns=t,
                                  session=cfg['session'], model_id=cfg['model_id'], frame_id=cfg['navigation']['frame_id'],
                                  origin=tuple(cfg['navigation']['geodetic_origin']), pose_chain=g['chain'],
                                  xyz=g['world'][:, :3], probability=prob, pixels=uv, valid=np.ones(len(uv), bool),
                                  point_index=s['point_index'], point_time_ns=s['point_time_ns'], source=source_map)
                delta, reason = native.observe(obs, np.concatenate([g['geometry_world'], g['world']]),
                                               np.concatenate([g['geometry_origins'], g['origins']]), g['rgb'])
                map_ms = (time.monotonic_ns() - started) / 1e6
                if reason is None:
                    cloud_rec = sources[('cloud', g['cloud_stamp'])]['record_ns']
                    bracket = core.pose_emitted_after(g['cloud_stamp'] + 100_000_000) or record
                    avail = max(record + int(timing['predictor_ms'] * 1e6), cloud_rec, bracket) + int(map_ms * 1e6)
                    core.add_map_delta(delta, avail, dict(image_stamp_ns=t, image_record_ns=record, seg_ms=timing['predictor_ms'],
                                                          map_ms=map_ms, cloud_stamp_ns=g['cloud_stamp']))
                    delta_arrays.append(delta)
                    delta_frames.append((t, len(delta), avail))
                    if len(delta_arrays) >= 50:
                        flush_deltas()
                    state['accepted'] += 1
                    mapped = True
            except PoseSupportError as exc:
                reason = str(exc)
                map_ms = (time.monotonic_ns() - started) / 1e6
            if not mapped:
                reasons[reason] += 1
        raw, seg = display_images(rgb, boxed, cfg['roi_bottom'])
        shown.append((record, record + int(timing['predictor_ms'] * 1e6), raw, seg, t, timing['predictor_ms']))
        frames.write(json.dumps(dict(source_stamp_ns=t, source_record_ns=record, mapped=mapped, reason=reason,
                                     map_ms=map_ms, available_ns=avail, timing=timing), separators=(',', ':')) + '\n')

    def run_ticks(limit):
        while state['next_tick'] <= limit:
            tau = state['next_tick']
            raw = seg = None
            for rec, ready, r, s_, stamp, seg_ms in reversed(shown):
                if raw is None and rec <= tau:
                    raw, info = r, (rec, stamp, seg_ms)
                if seg is None and ready <= tau:
                    seg = s_
                if raw is not None and seg is not None:
                    break
            if raw is not None:
                renderer.set_camera(raw, seg if seg is not None else raw, info[0], info[1], info[2])
            core.tick(tau)
            state['next_tick'] += period

    def drain(now, final=False):
        while pending and (final or now - pending[0][1] >= 1_000_000_000):
            process_image(pending.popleft())
        run_ticks(end if final else now - 1_000_000_000)

    try:
        for row, payload, digest in reader:
            kind = kinds[int(row['kind'])]
            t = int(row['stamp'])
            record = int(row['record'])
            last_record = record
            source = dict(kind=kind, file=int(row['file']), id=int(row['id']), stamp_ns=t, record_ns=record, cdr_sha256=digest)
            counts[kind] += 1
            if kind in ['imu', 'gnss']:
                nav.push(kind, deserialize_message(payload, Imu if kind == 'imu' else GnssNav), record)
                tap(record)
            elif kind == 'cloud':
                geo.clouds[t] = LazyMessage(payload, PointCloud2)
                sources[(kind, t)] = source
                while len(geo.clouds) > 48:
                    old, _ = geo.clouds.popitem(last=False)
                    sources.pop(('cloud', old), None)
            else:
                msg = LazyMessage(payload, Image_, image=True)
                camera.add_image(msg)
                pending.append((t, record, inference.submit(infer, msg), source))
            drain(record)
            now = time.monotonic()
            if now - last_guard > 10:
                check()
                last_guard = now
            if now - last_progress > 5:
                prog = dict(status='running', source_progress_s=(last_record - start) / 1e9, duration_s=cfg['duration_s'],
                            ticks=core.counts['ticks'], segmented=state['segmented'], map_accepted=state['accepted'],
                            state=core.planner.state, wall_s=now - begin, video_frames=renderer.index)
                write(out / 'progress.json', prog)
                print(json.dumps(prog, ensure_ascii=False, separators=(',', ':')), flush=True)
                last_progress = now
        nav.finish()
        tap(last_record + 2_000_000_000)
        drain(last_record, True)
        flush_deltas()
        assert dict(counts) == dict(expected), (counts, expected)
        assert state['segmented'] == counts['image']
        completed = True
    except BaseException:
        failure = traceback.format_exc()
        raise
    finally:
        reader.close()
        inference.shutdown(wait=True, cancel_futures=True)
        frames.close()
        nav.save(dict(ordered_original_replay=True, all_expected_received=dict(counts) == dict(expected)))
        nav.close()
        core.close()
        renderer.close()
        native.close()
        write(out / 'events.json', core.planner.events)
        sim = summarize(out / 'ticks.jsonl', core)
        summary = dict(completed=completed, full_bag_reached_end=completed and args.start_offset == 0 and args.duration is None,
                       expected=dict(expected), processed=dict(counts), images_segmented=state['segmented'],
                       map_attempted=state['attempted'], map_accepted=state['accepted'], map_skipped=dict(reasons),
                       source_duration_s=(end - start) / 1e9, wall_s=time.monotonic() - begin, model_warmup_s=warmup_s,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                       raw_files_unchanged=unchanged(), ros_publishers_started=False, vehicle_commands_sent=False,
                       can_socket_opened=False, video_frames=renderer.index, failure=failure, simulation=sim)
        write(out / 'summary.json', summary)
        write(out / 'progress.json', dict(status='complete' if completed else 'failed', **{k: summary[k] for k in
                                         ['completed', 'wall_s', 'video_frames', 'failure']}))
        print(json.dumps({k: summary[k] for k in ['completed', 'wall_s', 'video_frames', 'map_accepted']}, ensure_ascii=False), flush=True)


from sensor_msgs.msg import Image as Image_  # noqa: E402

if __name__ == '__main__':
    main()
