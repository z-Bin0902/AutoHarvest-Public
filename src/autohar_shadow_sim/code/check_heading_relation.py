"""Receiver heading vs vehicle travel direction in the user's convention (read-only).

User convention (2026-10-30): receiver heading = vehicle heading + X (compass, clockwise from north);
X = 90 for the standard install (main antenna left, secondary right), X = 270 when the two are swapped.
Code convention (navigation_stream / inertial_filter): heading = (raw - offset) % 360, ENU yaw = pi - heading,
hence raw = compass + 90 + offset, i.e. offset = X - 90.

raw receiver heading = corrected_heading_deg + configured offset; vehicle heading = GNSS-aided velocity course
while moving >= 0.5 m/s (forward travel dominates; reversing shows up as X - 180).
"""
import bisect
import csv
import json
import math
import sys
from pathlib import Path

run, out = Path(sys.argv[1]), Path(sys.argv[2])
offset = float(json.loads((run / 'run_config.json').read_text()).get('gnss_heading_offset_deg', 180.0))
vel = []
with (run / 'navigation/trajectory.csv').open() as f:
    for r in csv.DictReader(f):
        vel.append((int(r['stamp_ns']), float(r['ve_mps']), float(r['vn_mps'])))
ts = [v[0] for v in vel]
xs = []
for line in open(run / 'navigation/navigation_events.jsonl'):
    e = json.loads(line)
    if e.get('event') != 'gnss_heading' or not e.get('used'):
        continue
    i = bisect.bisect_left(ts, e['stamp_ns'])
    if i >= len(ts) or abs(ts[i] - e['stamp_ns']) > 5e7:
        continue
    _, ve, vn = vel[i]
    if math.hypot(ve, vn) < .5:
        continue
    course = math.degrees(math.atan2(ve, vn)) % 360
    raw = (e['corrected_heading_deg'] + offset) % 360
    xs.append((raw - course) % 360)
near = lambda c: [((x - c + 180) % 360) - 180 for x in xs if abs(((x - c + 180) % 360) - 180) < 30]
res = dict(method=__doc__, offset_in_code_deg=offset, samples=len(xs))
for c in (0, 90, 180, 270):
    d = sorted(near(c))
    res['X_near_%d' % c] = dict(fraction=round(len(d) / max(1, len(xs)), 4),
                                median_deg=round(c + d[len(d) // 2], 2) if d else None)
best = max((0, 90, 180, 270), key=lambda c: res['X_near_%d' % c]['fraction'])
res['conclusion'] = 'receiver heading = vehicle heading + %s deg (%s); code offset = X - 90 = %d' % (
    res['X_near_%d' % best]['median_deg'], {90: 'standard install', 270: 'main/secondary swapped'}.get(best, 'unexpected'), best - 90)
print(json.dumps({k: v for k, v in res.items() if k != 'method'}, ensure_ascii=False))
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
