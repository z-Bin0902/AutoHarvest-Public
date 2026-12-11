"""Static-feature check for a heading-dependent map offset (read-only).

The east field-boundary ridge is impassable ground that harvesting does not change. Its
east coordinate is measured per 2 m northing bin separately from observations made while the
recorded vehicle drove north and while it drove south. A position error fixed in the vehicle
frame (lever arm, sensor translation) shifts the two by twice its lateral component; a correct
pose gives the same ridge line from both directions.
"""
import json, math, sys
from pathlib import Path
import numpy as np
BAND = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (-99., 99.)
run = Path(sys.argv[1]); start = int(json.loads((run / 'run_config.json').read_text())['start_ns'])
ticks = np.array([(r['t'], r['act']['x'], r['act']['y'], r['act']['yaw']) for r in map(json.loads, open(run / 'ticks.jsonl')) if r['act']])
obs = {'north': [], 'south': []}
for p in sorted((run / 'deltas').glob('*.npz')):
    z = np.load(p); rec, stamps, counts = z['records'], z['stamps'], z['counts']; off = np.r_[0, np.cumsum(counts)]
    for j, s in enumerate(stamps):
        t = (int(s) - start) / 1e9
        i = int(np.clip(np.searchsorted(ticks[:, 0], t), 0, len(ticks) - 1))
        yaw = ticks[i, 3]
        d = 'north' if abs(yaw - 90) < 25 else 'south' if abs(yaw + 90) < 25 else None
        if d is None:
            continue
        rows = rec[off[j]:off[j + 1]]
        rows = rows[(rows['layer'] == 1) & (rows['active'] == 1) & (rows['semantic'] == 3)]
        rng = np.hypot(rows['x'] - ticks[i, 1], rows['y'] - ticks[i, 2])
        h = math.radians(yaw)
        fwd = (rows['x'] - ticks[i, 1]) * math.cos(h) + (rows['y'] - ticks[i, 2]) * math.sin(h)
        keep = (rows['x'] > 144) & (rows['x'] < 158) & (rng < 25) & (fwd >= BAND[0]) & (fwd < BAND[1])
        rows = rows[keep]
        if len(rows):
            obs[d].append(np.column_stack([rows['x'], rows['y'], np.full(len(rows), t), np.full(len(rows), ticks[i, 1])]))
res = {}
for d in obs:
    a = np.concatenate(obs[d]) if obs[d] else np.empty((0, 4))
    res[d] = a
    print(d, len(a), 'time range', (a[:, 2].min(), a[:, 2].max()) if len(a) else None)
bins = np.arange(-30, 106, 2.)
rows = []
for b in bins:
    e = {}
    for d, a in res.items():
        m = (a[:, 1] >= b) & (a[:, 1] < b + 2)
        if m.sum() >= 8:
            # ridge centre: densest 1.5 m wide east band of impassable cells
            xs = a[m, 0]
            cand = np.arange(144, 157, .25)
            cnt = [((xs >= c) & (xs < c + 1.5)).sum() for c in cand]
            k = int(np.argmax(cnt))
            sel = (xs >= cand[k]) & (xs < cand[k] + 1.5)
            e[d] = (float(np.median(xs[sel])), int(sel.sum()), float(np.median(a[m, 3])))
    if len(e) == 2:
        rows.append(dict(north_m=b, ridge_E_from_northbound=round(e['north'][0], 2), ridge_E_from_southbound=round(e['south'][0], 2),
                         diff_m=round(e['south'][0] - e['north'][0], 2), cells=(e['north'][1], e['south'][1]),
                         vehicle_E=(round(e['north'][2], 1), round(e['south'][2], 1))))
for r in rows:
    print(r)
diffs = [r['diff_m'] for r in rows]
out = dict(method=__doc__, forward_band_m=BAND, bins=rows, median_south_minus_north_m=float(np.median(diffs)) if diffs else None,
           expected_if_main_antenna_is_actually_right=-2.4, n_bins=len(rows))
print('median south-north', out['median_south_minus_north_m'])
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=1))
