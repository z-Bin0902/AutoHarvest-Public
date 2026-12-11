"""Height above the vehicle ground per semantic class of the planar map layer (read-only).

h = z of the native planar cell (mean LiDAR point height of the labelled cell) - ground height of the vehicle
reference C at the time the frame was recorded (C z = IMU height - 3.04 m, the measured IMU height above C;
the paddy is levelled, so this is the local field level within the 4-30 m observation range).
Only active, labelled cells within 4-30 m of the vehicle. Output: percentiles per class, overall and by range.
"""
import bisect
import csv
import json
import sys
from pathlib import Path
import numpy as np

run, out = Path(sys.argv[1]), Path(sys.argv[2])
IMU_ABOVE_C = 3.04
T, E, N, U = [], [], [], []
with (run / 'navigation/trajectory.csv').open() as f:
    for r in csv.DictReader(f):
        T.append(int(r['stamp_ns'])); E.append(float(r['imu_e_m'])); N.append(float(r['imu_n_m'])); U.append(float(r['imu_u_m']))
T = np.asarray(T); E = np.asarray(E); N = np.asarray(N); U = np.asarray(U)
names = {0: 'rice', 1: 'road', 2: 'harvested', 3: 'non_traversable'}
h_all = {k: [] for k in names}
h_band = {k: {'near_4_12m': [], 'far_12_30m': []} for k in names}
for fn in sorted((run / 'deltas').glob('*.npz')):
    z = np.load(fn)
    rec, stamps, counts = z['records'], z['stamps'], z['counts']
    off = np.r_[0, np.cumsum(counts)]
    for i, s in enumerate(stamps):
        rows = rec[off[i]:off[i + 1]]
        rows = rows[(rows['layer'] == 1) & (rows['active'] == 1) & (rows['semantic'] < 4)]
        if not len(rows):
            continue
        j = int(np.clip(np.searchsorted(T, int(s)), 1, len(T) - 1))
        ground = U[j] - IMU_ABOVE_C
        d = np.hypot(rows['x'] - E[j], rows['y'] - N[j])
        keep = (d >= 4) & (d <= 30)
        rows, d = rows[keep], d[keep]
        h = rows['z'] - ground
        for k in names:
            m = rows['semantic'] == k
            h_all[k].append(h[m])
            h_band[k]['near_4_12m'].append(h[m & (d < 12)])
            h_band[k]['far_12_30m'].append(h[m & (d >= 12)])


def pct(v):
    v = np.concatenate(v) if v else np.empty(0)
    if not len(v):
        return None
    q = np.percentile(v, [2, 10, 25, 50, 75, 90, 98])
    return dict(n=int(len(v)), **{'p%d' % p: round(float(x), 3) for p, x in zip([2, 10, 25, 50, 75, 90, 98], q)})


res = dict(method=__doc__, run=str(run), classes={names[k]: pct(h_all[k]) for k in names},
           by_range={names[k]: {b: pct(v) for b, v in h_band[k].items()} for k in names})
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res['classes'], ensure_ascii=False, indent=1))
print(json.dumps(res['by_range'], ensure_ascii=False))
