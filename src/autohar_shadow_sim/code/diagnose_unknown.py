"""Why are map cells grey (unknown / conflict)?  Read-only diagnosis of a saved full run.

Replays the planar layer of results/<run>/deltas in availability order, keeps the
last native row per cell, and at sample times classifies the grey cells around the
vehicle by the native-map rule that produced them:

  conflict_valid   native label is valid, latest frame disagreed (flags CON|PEND);
                   the old grid turned these into CONFLICT
  pending_timeout  disagreement lasted > pending_limit_s -> native label U
  ambiguous        posterior below confidence/margin -> native label U
  cleared          3-D voxel cleared by free-space rays -> cell inactive

new_rule_grey counts what stays grey under the 2026-10-30 grid rule (planning_core.apply_delta):
native label U that is not a carved cell with an earlier label (tall carved impassable cells,
which also turn grey, are not separated here).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

U, UF, UNC, CON, PEND, CLEAR = 65535, 1, 2, 4, 8, 64
REASONS = ['valid', 'conflict_valid', 'pending_timeout', 'ambiguous', 'cleared']


def reason_of(sem, flags, active):
    r = np.zeros(sem.shape, np.uint8)
    r[(sem != U) & ((flags & (CON | PEND)) != 0)] = 1
    r[(sem == U) & ((flags & PEND) != 0)] = 2
    r[(sem == U) & ((flags & PEND) == 0)] = 3
    r[active == 0] = 4
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=float, default=10.)
    ap.add_argument('--radius', type=float, default=30.)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / 'run_config.json').read_text())
    start = int(cfg['start_ns'])
    b = cfg['video_bounds_m']
    cell = .25
    x0, y0 = b[0] - 20, b[1] - 20
    W, H = int((b[2] + 20 - x0) / cell) + 1, int((b[3] + 20 - y0) / cell) + 1
    sem = np.full((H, W), U, np.uint16)
    flags = np.zeros((H, W), np.uint16)
    active = np.ones((H, W), np.uint8)
    seen = np.zeros((H, W), bool)
    tobs = np.full((H, W), np.nan, np.float32)
    last_valid = np.full((H, W), 255, np.uint8)
    xv_last = np.full((H, W), np.nan, np.float32)     # forward distance of the cell at its last observation

    ticks = []
    with (run / 'ticks.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            act = r.get('act') or r.get('actual')
            if act and act.get('x') is not None:
                ticks.append((r['t'], act['x'], act['y'], math.radians(act['yaw'])))
    tt = np.array([t[0] for t in ticks])

    def pose(t):
        i = min(len(tt) - 1, max(0, int(np.searchsorted(tt, t))))
        return ticks[i][1:]

    frames = []
    for p in sorted((run / 'deltas').glob('*.npz')):
        z = np.load(p)
        rec, stamps, counts = z['records'], z['stamps'], z['counts']
        avail = z['available_ns']
        off = np.r_[0, np.cumsum(counts)]
        for i, s in enumerate(stamps):
            rows = rec[off[i]:off[i + 1]]
            frames.append(((int(avail[i]) - start) / 1e9, rows[rows['layer'] == 1]))
    frames.sort(key=lambda f: f[0])

    samples, next_t = [], a.every
    hist_bins = np.arange(-10, 41, 1.)
    for t, rows in frames + [(1e9, None)]:
        while t > next_t and next_t < frames[-1][0]:
            px, py, pyaw = pose(next_t)
            ys, xs = np.mgrid[0:H, 0:W]
            near = seen & (np.hypot(x0 + (xs + .5) * cell - px, y0 + (ys + .5) * cell - py) < a.radius)
            rs = reason_of(sem[near], flags[near], active[near])
            grey = rs > 0
            new_grey = (sem[near] == U) & ~((active[near] == 0) & (last_valid[near] != 255))
            samples.append(dict(t=next_t, cells=int(near.sum()),
                                **{k: int((rs == i).sum()) for i, k in enumerate(REASONS)},
                                grey_with_prior_label=int((grey & (last_valid[near] != 255)).sum()),
                                new_rule_grey=int(new_grey.sum())))
            next_t += a.every
        if rows is None:
            break
        ix = ((rows['x'] - x0) / cell).astype(np.int64)
        iy = ((rows['y'] - y0) / cell).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
        rows, ix, iy = rows[ok], ix[ok], iy[ok]
        sem[iy, ix] = rows['semantic']
        flags[iy, ix] = rows['flags']
        active[iy, ix] = rows['active']
        seen[iy, ix] = True
        tobs[iy, ix] = rows['observed_s']
        good = (rows['semantic'] != U) & ((rows['flags'] & (CON | PEND)) == 0) & (rows['active'] == 1)
        last_valid[iy[good], ix[good]] = rows['semantic'][good].astype(np.uint8)
        px, py, pyaw = pose(t)
        xv_last[iy, ix] = (rows['x'] - px) * math.cos(pyaw) + (rows['y'] - py) * math.sin(pyaw)

    rs = reason_of(sem, flags, active)
    rs[~seen] = 255
    final = {k: int((rs == i).sum()) for i, k in enumerate(REASONS)}
    hist = {}
    for i, k in enumerate(REASONS):
        v = xv_last[rs == i]
        v = v[np.isfinite(v)]
        hist[k] = dict(p10=float(np.percentile(v, 10)) if len(v) else None,
                       p50=float(np.percentile(v, 50)) if len(v) else None,
                       p90=float(np.percentile(v, 90)) if len(v) else None,
                       counts=np.histogram(v, hist_bins)[0].tolist())
    grey = (rs > 0) & (rs < 255)
    out = dict(run=str(run), cell_m=cell, radius_m=a.radius, reasons=REASONS,
               final_all_seen=final, final_grey_with_prior_label=int((grey & (last_valid != 255)).sum()),
               final_prior_label_of_grey={str(k): int(((last_valid == k) & grey).sum()) for k in range(4)},
               forward_distance_at_last_observation_m=dict(bins=hist_bins.tolist(), **hist),
               samples=samples)
    keys = REASONS + ['grey_with_prior_label', 'new_rule_grey']
    agg = {k: sum(s[k] for s in samples) for k in keys + ['cells']}
    out['near_vehicle_mean_fraction'] = {k: agg[k] / max(1, agg['cells']) for k in keys}
    out['near_vehicle_mean_fraction']['old_rule_grey'] = 1 - out['near_vehicle_mean_fraction']['valid']
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    try:
        import cv2
        pal = np.array([[60, 160, 46], [184, 126, 55], [45, 174, 230], [70, 60, 220], [139, 125, 115]], np.uint8)
        img = np.full((H, W, 3), 30, np.uint8)
        lab = np.where(sem == U, 4, np.minimum(sem, 4)).astype(np.int64)
        img[seen] = pal[lab[seen]] // 2 + 40
        col = {1: (255, 0, 255), 2: (0, 0, 255), 3: (255, 255, 255), 4: (0, 255, 255)}
        for i, c in col.items():
            img[rs == i] = c
        cv2.imwrite(str(Path(a.out).with_suffix('.png')), img[::-1])
    except ImportError:
        pass
    print(json.dumps(dict(final=final, near=out['near_vehicle_mean_fraction'],
                          xv={k: (hist[k]['p10'], hist[k]['p50'], hist[k]['p90']) for k in REASONS}), indent=1))


if __name__ == '__main__':
    main()
