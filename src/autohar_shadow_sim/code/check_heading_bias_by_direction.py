"""Dual-antenna heading vs ground track, per travel direction (read-only).

Vehicle heading from the receiver: compass = raw - X with raw = corrected_heading_deg + configured offset
and X = 270 (this recording, antennas swapped). Ground track: direction of the fused IMU position over a
+-1 s window (dominated by the 3 cm GNSS position fixes), straight driving only (track direction changes
< 1 deg across the window), forward travel >= 0.5 m/s.

A constant difference in every direction is a heading constant error (baseline not exactly perpendicular
to the vehicle axis, or receiver heading bias). A crab angle of a tracked vehicle under one-sided header load
would also be constant in the vehicle frame while harvesting, but should vanish on the road.
"""
import bisect
import csv
import json
import math
import sys
from pathlib import Path

run, out = Path(sys.argv[1]), Path(sys.argv[2])
X = float(sys.argv[3]) if len(sys.argv) > 3 else 270.
offset = float(json.loads((run / 'run_config.json').read_text()).get('gnss_heading_offset_deg', 180.0))
T, E, N = [], [], []
with (run / 'navigation/trajectory.csv').open() as f:
    for r in csv.DictReader(f):
        T.append(int(r['stamp_ns'])); E.append(float(r['imu_e_m'])); N.append(float(r['imu_n_m']))


def at(t):
    i = bisect.bisect_left(T, t)
    if i <= 0 or i >= len(T) or T[i] - T[i - 1] > 2e8:
        return None
    a = (t - T[i - 1]) / (T[i] - T[i - 1])
    return E[i - 1] + a * (E[i] - E[i - 1]), N[i - 1] + a * (N[i] - N[i - 1])


def course(p, q):
    return math.degrees(math.atan2(q[0] - p[0], q[1] - p[1])) % 360


wrap = lambda d: (d + 180) % 360 - 180
rows = []
for line in open(run / 'navigation/navigation_events.jsonl'):
    e = json.loads(line)
    if e.get('event') != 'gnss_heading' or not e.get('used'):
        continue
    t = e['stamp_ns']
    p0, p1, p2 = at(t - 1_000_000_000), at(t), at(t + 1_000_000_000)
    if None in (p0, p1, p2) or math.dist(p0, p2) / 2 < .5:
        continue
    c1, c2, c = course(p0, p1), course(p1, p2), course(p0, p2)
    if abs(wrap(c1 - c2)) > 1.:
        continue
    h = ((e['corrected_heading_deg'] + offset) - X) % 360
    d = wrap(h - c)
    if abs(d) > 30:       # reversing or turning on the spot
        continue
    rows.append(dict(t=(t - T[0]) / 1e9, course=c, diff=d, speed=math.dist(p0, p2) / 2))


def stats(v):
    v = sorted(v)
    if not v:
        return None
    q = lambda f: round(v[min(len(v) - 1, int(f * len(v)))], 2)
    return dict(n=len(v), median_deg=q(.5), p25_deg=q(.25), p75_deg=q(.75))


res = dict(method=__doc__, run=str(run), X_deg=X, straight_forward_samples=len(rows),
           sign='positive = receiver-derived vehicle heading clockwise (to the right) of the ground track',
           all=stats([r['diff'] for r in rows]), by_direction={}, by_speed={}, by_time={})
for name, c0 in (('N', 0), ('E', 90), ('S', 180), ('W', 270)):
    res['by_direction'][name] = stats([r['diff'] for r in rows if abs(wrap(r['course'] - c0)) <= 25])
for lo, hi in ((.5, .9), (.9, 1.3), (1.3, 9)):
    res['by_speed']['%.1f-%.1f m/s' % (lo, hi)] = stats([r['diff'] for r in rows if lo <= r['speed'] < hi])
for lo in range(0, 2400, 600):
    res['by_time']['%d-%d s' % (lo, lo + 600)] = stats([r['diff'] for r in rows if lo <= r['t'] < lo + 600])
print(json.dumps({k: v for k, v in res.items() if k != 'method'}, ensure_ascii=False, indent=1))
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
