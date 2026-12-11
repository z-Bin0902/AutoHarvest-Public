"""Where in the recording does the recorded header sit ~one swath past the detected edge? (read-only)

Per 2-minute bucket: cutting ticks (rice in front of the cutter, moving forward > 0.3 m/s, |yaw rate| < 3 deg/s)
and the share whose overlap exceeds 2 m (edge near the far end of the 2.88 m header), plus the mean heading.
"""
import json
import math
import sys
from collections import defaultdict

out = {}
for r in sys.argv[1:]:
    b = defaultdict(lambda: [0, 0, 0., 0.])
    for line in open(r + '/ticks.jsonl'):
        d = json.loads(line)
        e, a = d.get('edge'), d.get('act')
        if not e or not a or not e.get('cut_now') or a['v'] <= .3 or abs(a['w']) >= 3:
            continue
        k = int(d['t'] // 120) * 2
        b[k][0] += 1
        b[k][1] += e['ov'] > 2
        b[k][2] += math.cos(math.radians(a['yaw']))
        b[k][3] += math.sin(math.radians(a['yaw']))
    out[r] = {k: (n, round(w / n, 2), round(math.degrees(math.atan2(s, c)))) for k, (n, w, c, s) in sorted(b.items())}
keys = sorted(set().union(*[set(v) for v in out.values()]))
print('min   ' + '  '.join('%-24s' % r.split('/')[-1] for r in out))
for k in keys:
    print('%3d-%-3d' % (k, k + 2) + '  '.join('%-24s' % ('n=%d far=%.2f yaw=%d' % out[r][k] if k in out[r] else '-') for r in out))
