"""Height of cleared vs kept impassable cells (read-only; saved full run)."""
import csv, json, sys
from pathlib import Path
import numpy as np
run = Path(sys.argv[1]); cfg = json.loads((run / 'run_config.json').read_text()); start = int(cfg['start_ns'])
tz = []
with (run / 'navigation/trajectory.csv').open() as f:
    r = csv.reader(f); h = next(r); i = h.index('imu_u_m')
    for k, row in enumerate(r):
        if k % 20 == 0: tz.append((int(row[0]), float(row[i]) - 3.04))
tz = np.array(tz)
frames = []
for p in sorted((run / 'deltas').glob('*.npz')):
    z = np.load(p); rec, stamps, counts = z['records'], z['stamps'], z['counts']; off = np.r_[0, np.cumsum(counts)]
    for j, s in enumerate(stamps):
        rows = rec[off[j]:off[j + 1]]; frames.append((int(s), rows[rows['layer'] == 1]))
frames.sort(key=lambda f: f[0])
last = {}
for s, rows in frames:
    gz = np.interp(s, tz[:, 0], tz[:, 1])
    for kx, ky, sem, act, zz, obs in zip(rows['kx'], rows['ky'], rows['semantic'], rows['active'], rows['z'], rows['observed_s']):
        last[(int(kx), int(ky))] = (int(sem), int(act), float(zz) - gz, float(obs))
arr = np.array([v for v in last.values()])
for name, m in [('blocked_active', (arr[:, 0] == 3) & (arr[:, 1] == 1)), ('blocked_cleared', (arr[:, 0] == 3) & (arr[:, 1] == 0)),
                ('rice_cleared', (arr[:, 0] == 0) & (arr[:, 1] == 0)), ('rice_active', (arr[:, 0] == 0) & (arr[:, 1] == 1)),
                ('harv_cleared', (arr[:, 0] == 2) & (arr[:, 1] == 0)), ('road_cleared', (arr[:, 0] == 1) & (arr[:, 1] == 0))]:
    z = arr[m, 2]
    print(name, int(m.sum()), 'z_rel p10/50/90/99', np.round(np.percentile(z, [10, 50, 90, 99]), 2) if len(z) else None,
          'frac>1.0', round(float((z > 1.0).mean()), 3) if len(z) else None, 'frac>1.5', round(float((z > 1.5).mean()), 3) if len(z) else None)
bc = (arr[:, 0] == 3) & (arr[:, 1] == 0)
t = arr[bc, 3]; print('cleared blocked by last-observed minute', np.histogram(t, np.arange(0, 2300, 120))[0].tolist())
keys = np.array([k for k, v in last.items()]); hi = bc & (arr[:, 2] > 1.2)
print('tall cleared blocked cells', int(hi.sum()), 'x range', keys[hi, 0].min() * .25 if hi.any() else None, keys[hi, 0].max() * .25 if hi.any() else None,
      'y range', keys[hi, 1].min() * .25 if hi.any() else None, keys[hi, 1].max() * .25 if hi.any() else None)
