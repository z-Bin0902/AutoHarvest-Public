"""How often does the native map report a cell as impassable / passable? (read-only, saved full run)

Counts active planar rows per cell over the whole run: impassable (low, <= 1.4 m above the recorded
ground) and rice/road/harvested. Used to choose ridge_memory evidence thresholds.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
start = int(json.loads((run / 'run_config.json').read_text())['start_ns'])
tz = []
with (run / 'navigation/trajectory.csv').open() as f:
    rd = csv.reader(f)
    h = next(rd)
    k = h.index('imu_u_m')
    for i, row in enumerate(rd):
        if i % 25 == 0:
            tz.append(((int(row[0]) - start) / 1e9, float(row[k]) - 3.04))
tz = np.array(tz)
pos, neg, wpos = {}, {}, {}
P, N, W = [], [], []
for p in sorted((run / 'deltas').glob('*.npz')):
    z = np.load(p)
    rec, stamps, counts = z['records'], z['stamps'], z['counts']
    off = np.r_[0, np.cumsum(counts)]
    for j, s in enumerate(stamps):
        r = rec[off[j]:off[j + 1]]
        r = r[(r['layer'] == 1) & (r['active'] == 1) & (r['semantic'] != 65535)]
        gz = float(np.interp((int(s) - start) / 1e9, tz[:, 0], tz[:, 1]))
        key = r['kx'].astype(np.int64) * 100000 + r['ky']
        b = (r['semantic'] == 3) & (r['z'] - gz <= 1.4)
        o = np.isin(r['semantic'], (0, 1, 2))
        P.append(key[b]); W.append(r['confidence'][b]); N.append(key[o])
P, W, N = np.concatenate(P), np.concatenate(W), np.concatenate(N)
up, cp = np.unique(P, return_counts=True)
un, cn = np.unique(N, return_counts=True)
q = lambda v: np.percentile(v, [10, 25, 50, 75, 90, 99]).round(1).tolist()
print('rows per delta-frame: positive', len(P), 'negative', len(N))
print('cells ever impassable', len(up), 'count pct 10..99', q(cp), 'mean conf', round(float(W.mean()), 3))
print('cells ever passable  ', len(un), 'count pct 10..99', q(cn))
both = np.intersect1d(up, un)
print('cells both', len(both))
# east ridge strip (old coordinates x 144-158) for orientation
kx = up // 100000
m = (kx * .25 > 146) & (kx * .25 < 156)
print('east-ridge region impassable cells', int(m.sum()), 'count pct', q(cp[m]) if m.any() else None)
