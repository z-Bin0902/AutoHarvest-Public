"""Header overlap over harvested ground for the recorded vehicle, per run (read-only).

overlap = how far the detected harvested/crop edge lies inside the header from its harvested-side end.
'cutting' = map says rice in front of the cutter, recorded vehicle moving forward > 0.3 m/s, |yaw rate| < 3 deg/s.
"""
import json
import sys

import numpy as np

for r in sys.argv[1:]:
    ov, ovc, side = [], [], []
    for line in open(r + '/ticks.jsonl'):
        d = json.loads(line)
        e, a = d.get('edge'), d.get('act')
        if not e or not a:
            continue
        ov.append(e['ov'])
        if e.get('cut_now') and a['v'] > .3 and abs(a['w']) < 3:
            ovc.append(e['ov'])
            side.append(e['side'])
    p = lambda x: np.round(np.percentile(x, [5, 25, 50, 75, 95]), 2).tolist() if x else None
    print(r.split('results/')[-1], 'all', len(ov), p(ov), '| cutting', len(ovc), p(ovc), 'side+', round(float(np.mean(np.array(side) > 0)), 2) if side else None)
