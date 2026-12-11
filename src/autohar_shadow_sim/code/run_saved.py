"""Development/regression mode: same causal core fed by a previously saved full replay.

Inputs (read-only): saved map deltas, frame timings and the fused trajectory with its
emit receipt times. No camera, model, ROS or vehicle interface is started.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_paths import ROOT, load_config  # noqa: E402
CFG = load_config()
sys.path.insert(0, str(Path(CFG['base_root']) / 'code'))
sys.path.insert(0, str(HERE))
from bindings import read, write  # noqa: E402  (also sets read-only source paths)
from rigid_reference import reference_state  # noqa: E402
import numpy as np  # noqa: E402
from sim_core import SimCore  # noqa: E402
from summary import summarize  # noqa: E402


class SavedDeltas:
    """Stream saved map frames in image order, keeping only the planar layer."""
    def __init__(self, saved, core):
        self.core = core
        self.timing = {}
        with (saved / 'frames.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                if r.get('mapped'):
                    self.timing[r['source_stamp_ns']] = (r['source_record_ns'], r.get('cloud_stamp_ns'),
                                                         r['timing']['predictor_ms'], r['map_ms'], r.get('available_ns'))
        self.files = sorted((saved / 'deltas').glob('*.npz'))
        self.pending = []
        self.fi = 0

    def _load(self):
        z = np.load(self.files[self.fi])
        self.fi += 1
        rec, stamps, counts = z['records'], z['stamps'], z['counts']
        avail = z['available_ns'] if 'available_ns' in z.files else [None] * len(stamps)
        off = np.r_[0, np.cumsum(counts)]
        for i, s in enumerate(stamps):
            rows = rec[off[i]:off[i + 1]]
            self.pending.append((int(s), rows[rows['layer'] == 1].copy(), avail[i]))

    def feed_until(self, tau):
        while True:
            if not self.pending:
                if self.fi >= len(self.files):
                    return
                self._load()
            s, rows, saved_avail = self.pending[0]
            record, cloud, seg_ms, map_ms, frame_avail = self.timing[s]
            if record > tau:
                return
            self.pending.pop(0)
            if saved_avail is not None or frame_avail is not None:   # full-run output: reuse its modelled availability
                avail = int(saved_avail if saved_avail is not None else frame_avail)
            else:
                bracket = self.core.pose_emitted_after(cloud + 100_000_000) or record
                avail = max(record, bracket, cloud + 100_000_000) + int((seg_ms + map_ms) * 1e6)
            self.core.add_map_delta(rows, avail, dict(image_stamp_ns=s, image_record_ns=record, seg_ms=seg_ms,
                                                      map_ms=map_ms, cloud_stamp_ns=cloud))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--start', type=float, default=0.)
    ap.add_argument('--duration', type=float)
    ap.add_argument('--snapshots', default='', help='comma separated tick times (s) to render without camera')
    ap.add_argument('--saved-run', default=None, help='replay source (default config saved_run); a results/full_* run works too')
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    base = read(CFG['base_config'])
    saved = Path(args.saved_run or CFG['saved_run'])
    run_cfg = read(saved / 'run_config.json')
    start = int(run_cfg['start_ns'])
    end = int(run_cfg['end_ns'])
    navcfg = base['navigation']
    b = base['video_bounds_m']
    bounds = [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20]
    renderer = None
    snaps = [float(x) for x in args.snapshots.split(',') if x.strip()]
    if snaps:
        from sim_render import SimRenderer
        renderer = SimRenderer(CFG, base, out, encode=False, snapshot_times=snaps)
    core = SimCore(CFG, navcfg, start, bounds, reference_state, out, renderer)
    if renderer:
        renderer.attach(core)
    with (saved / 'navigation/trajectory.csv').open() as f:
        rd = csv.reader(f)
        head = next(rd)
        ix = {k: i for i, k in enumerate(head)}
        for r in rd:
            core.add_pose(int(r[ix['stamp_ns']]), int(r[ix['chain_id']]),
                          [float(r[ix[k]]) for k in ['imu_e_m', 'imu_n_m', 'imu_u_m']],
                          [float(r[ix[k]]) for k in ['qx', 'qy', 'qz', 'qw']], int(r[ix['emit_receipt_ns']]))
    quality = saved / 'navigation/pose_quality.jsonl'
    if quality.exists():   # v4 quality gate as the full run saw it
        with quality.open() as f:
            for line in f:
                q = json.loads(line)
                core.add_quality(int(q['stamp_ns']), q.get('map_eligible', False), q.get('reason', ''))
    deltas = SavedDeltas(saved, core)
    t0 = start + int(args.start * 1e9)
    t1 = end if args.duration is None else min(end, t0 + int(args.duration * 1e9))
    period = int(1e9 / CFG['tick_hz'])
    first = t0 + (-(t0 - start)) % period
    wall = time.monotonic()
    tau = first
    while tau <= t1:
        deltas.feed_until(tau)
        core.tick(tau)
        if renderer and snaps and (tau - start) / 1e9 > max(snaps) + .05:
            break
        tau += period
    core.close()
    s = summarize(out / 'ticks.jsonl', core)
    s.update(mode='saved_replay_development', saved_run=str(saved), wall_s=time.monotonic() - wall,
             source_window_s=[(t0 - start) / 1e9, (min(tau, t1) - start) / 1e9])
    write(out / 'summary.json', s)
    write(out / 'events.json', core.planner.events)
    print(json.dumps({k: s[k] for k in ['ticks', 'state_seconds', 'wall_s']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
