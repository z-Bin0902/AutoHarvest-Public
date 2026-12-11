"""Heading-dependent map offset from static classes (read-only, saved full run).

Road and impassable ground (ridges, ditches) do not change while harvesting. Cells observed
as road/impassable are gridded separately for the four travel headings (N/E/S/W, +-25 deg) and
for near (4-14 m ahead) and far (14-30 m ahead) observations. Every pair of heading maps is
aligned by brute-force correlation over +-4 m; the shifts are fitted with
    shift(map j -> map i) = R(h_i) b - R(h_j) b
for a vehicle-frame offset b. A constant b in both range bands points to a translation error
(antenna lever arm, sensor position); b growing with range points to a yaw error (mount yaw or
heading offset): lateral error ~ forward distance x yaw error.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

CELL = .25
DIRS = {'N': 90., 'E': 0., 'S': -90., 'W': 180.}


def best_shift(A, B, r=16, min_overlap=300):
    H, W = A.shape
    best = (None, -2., 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            a = A[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            b = B[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            m = np.isfinite(a) & np.isfinite(b)
            n = int(m.sum())
            if n < min_overlap:
                continue
            u, v = a[m], b[m]
            if u.std() < .05 or v.std() < .05:
                continue
            c = float(np.corrcoef(u, v)[0, 1])
            if c > best[1]:
                best = ((dx * CELL, dy * CELL), c, n)
    return best


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    start = int(json.loads((run / 'run_config.json').read_text())['start_ns'])
    ticks = np.array([(r['t'], r['act']['x'], r['act']['y'], r['act']['yaw']) for r in map(json.loads, open(run / 'ticks.jsonl')) if r['act']])
    acc = {}
    for p in sorted((run / 'deltas').glob('*.npz')):
        z = np.load(p)
        rec, stamps, counts = z['records'], z['stamps'], z['counts']
        off = np.r_[0, np.cumsum(counts)]
        for j, s in enumerate(stamps):
            t = (int(s) - start) / 1e9
            i = int(np.clip(np.searchsorted(ticks[:, 0], t), 0, len(ticks) - 1))
            if abs(ticks[i, 0] - t) > .3:
                continue
            yaw = ticks[i, 3]
            d = next((k for k, v in DIRS.items() if abs((yaw - v + 180) % 360 - 180) < 25), None)
            if d is None:
                continue
            rows = rec[off[j]:off[j + 1]]
            rows = rows[(rows['layer'] == 1) & (rows['active'] == 1) & (rows['semantic'] != 65535)]
            h = math.radians(yaw)
            fwd = (rows['x'] - ticks[i, 1]) * math.cos(h) + (rows['y'] - ticks[i, 2]) * math.sin(h)
            for band, (lo, hi) in (('near', (4., 14.)), ('far', (14., 30.))):
                sel = (fwd >= lo) & (fwd < hi)
                if sel.any():
                    q = rows[sel]
                    acc.setdefault((d, band), []).append(np.column_stack([q['x'], q['y'], np.isin(q['semantic'], (1, 3))]).astype(np.float32))
    allpts = np.concatenate([np.concatenate(v) for v in acc.values()])
    x0, y0 = allpts[:, 0].min() - 5, allpts[:, 1].min() - 5
    W, H = int((allpts[:, 0].max() + 5 - x0) / CELL) + 1, int((allpts[:, 1].max() + 5 - y0) / CELL) + 1
    grids = {}
    for key, v in acc.items():
        a = np.concatenate(v)
        ix, iy = ((a[:, 0] - x0) / CELL).astype(int), ((a[:, 1] - y0) / CELL).astype(int)
        n, s = np.zeros((H, W)), np.zeros((H, W))
        np.add.at(n, (iy, ix), 1)
        np.add.at(s, (iy, ix), a[:, 2])
        with np.errstate(invalid='ignore', divide='ignore'):
            grids[key] = np.where(n >= 3, s / n, np.nan)
    result = dict(method=__doc__, observations={'%s_%s' % k: int(sum(len(x) for x in v)) for k, v in acc.items()})
    for band in ('near', 'far'):
        pairs = []
        ks = [d for d in DIRS if (d, band) in grids]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                s, c, n = best_shift(grids[(ks[i], band)], grids[(ks[j], band)])
                if s is not None and c > .4:
                    pairs.append(dict(i=ks[i], j=ks[j], shift_m=s, corr=round(c, 3), overlap_cells=n))
        A, y = [], []
        for pr in pairs:
            hi, hj = math.radians(DIRS[pr['i']]), math.radians(DIRS[pr['j']])
            R = lambda h: np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])
            A.append(R(hi) - R(hj))
            y.append(pr['shift_m'])
        fit = None
        if len(pairs) >= 2:
            A, y = np.concatenate(A), np.concatenate(y)
            b, *_ = np.linalg.lstsq(A, y, rcond=None)
            fit = dict(forward_m=round(float(b[0]), 3), left_m=round(float(b[1]), 3),
                       residual_rms_m=round(float(np.sqrt(np.mean((y - A @ b) ** 2))), 3))
        result[band] = dict(pairs=pairs, vehicle_frame_offset=fit)
        print(band, json.dumps(result[band], ensure_ascii=False))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
