"""Is there a heading-dependent offset in the map?  LiDAR-geometry-only check (read-only).

A position error that is fixed in the vehicle frame (wrong antenna lever arm, wrong sensor
translation) moves everything observed at heading h by R(h) b. Two observations of the same
ground from headings h_i, h_j then disagree by R(h_i) b - R(h_j) b. This script

  1. takes the 3-D voxel points of every accepted map frame (layer 0 of results/<run>/deltas,
     i.e. LiDAR points placed with the fused pose; no segmentation involved),
  2. groups them in 15 s windows of steady heading and grids a "tall" mask (point > 0.55 m
     above the vehicle ground: standing rice, ridges with grass, trees),
  3. aligns windows whose headings differ by > 45 deg (within 150 s, shared area) by brute-force
     correlation over +-4 m shifts, separately for near (<= 15 m) and far (15-35 m) points,
  4. fits b by least squares, and repeats with the alternative lever arm (main antenna on the
     right: points moved 1.2 m to the vehicle's left) to see which hypothesis aligns better.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

CELL = .25


def circ_mean(a):
    return math.atan2(np.sin(a).mean(), np.cos(a).mean())


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def grid(pts, tall, x0, y0, W, H):
    ix = ((pts[:, 0] - x0) / CELL).astype(int)
    iy = ((pts[:, 1] - y0) / CELL).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
    n = np.zeros((H, W))
    t = np.zeros((H, W))
    np.add.at(n, (iy[ok], ix[ok]), 1)
    np.add.at(t, (iy[ok], ix[ok]), tall[ok])
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n >= 2, t / n, np.nan)


def best_shift(A, B, r=16, min_overlap=600):
    """Shift (dx, dy) in metres that moves B onto A, correlation score, and the score at zero shift."""
    best, zero = (None, -2.), None
    H, W = A.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            a = A[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            b = B[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() < min_overlap:
                continue
            u, v = a[m], b[m]
            if u.std() < .05 or v.std() < .05:
                continue
            c = float(np.corrcoef(u, v)[0, 1])
            if dx == 0 and dy == 0:
                zero = c
            if c > best[1]:
                best = ((dx * CELL, dy * CELL), c)
    return best[0], best[1], zero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lever-shift', type=float, default=1.2, help='alternative hypothesis: points move this far to the vehicle left')
    a = ap.parse_args()
    run = Path(a.run)
    start = int(json.loads((run / 'run_config.json').read_text())['start_ns'])
    ticks = []
    for line in open(run / 'ticks.jsonl'):
        r = json.loads(line)
        if r['act']:
            ticks.append((r['t'], r['act']['x'], r['act']['y'], math.radians(r['act']['yaw'])))
    T = np.array(ticks)
    tz = []
    with (run / 'navigation/trajectory.csv').open() as f:
        rd = csv.reader(f)
        h = next(rd)
        k = h.index('imu_u_m')
        for i, row in enumerate(rd):
            if i % 50 == 0:
                tz.append(((int(row[0]) - start) / 1e9, float(row[k]) - 3.04))
    tz = np.array(tz)
    frames = []
    for p in sorted((run / 'deltas').glob('*.npz')):
        z = np.load(p)
        rec, stamps, counts = z['records'], z['stamps'], z['counts']
        off = np.r_[0, np.cumsum(counts)]
        for j, s in enumerate(stamps):
            rows = rec[off[j]:off[j + 1]]
            rows = rows[(rows['layer'] == 0) & (rows['active'] == 1)]
            t = (int(s) - start) / 1e9
            i = int(np.clip(np.searchsorted(T[:, 0], t), 0, len(T) - 1))
            if abs(T[i, 0] - t) > .3:
                continue
            frames.append((t, T[i, 1], T[i, 2], T[i, 3], float(np.interp(t, tz[:, 0], tz[:, 1])),
                           np.column_stack([rows['x'], rows['y'], rows['z']]).astype(np.float32)))
    print('frames', len(frames))
    # 15 s windows of steady heading while moving
    wins = []
    t0 = frames[0][0]
    while t0 < frames[-1][0]:
        fs = [f for f in frames if t0 <= f[0] < t0 + 15]
        t0 += 15
        if len(fs) < 30:
            continue
        yaw = np.array([f[3] for f in fs])
        m = circ_mean(yaw)
        if np.abs(wrap(yaw - m)).max() > math.radians(12):
            continue
        xy = np.array([[f[1], f[2]] for f in fs])
        if np.hypot(*(xy[-1] - xy[0])) < 3:      # standing still: no new viewpoint
            continue
        wins.append(dict(t=float(fs[0][0]), yaw=m, frames=fs))
    print('steady windows', len(wins))

    def points(w, band, shift):
        P, Tl = [], []
        for t, x, y, yaw, gz, pts in w['frames']:
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            sel = (d >= band[0]) & (d < band[1])
            q = pts[sel].copy()
            if shift:
                q[:, 0] += -math.sin(yaw) * shift
                q[:, 1] += math.cos(yaw) * shift
            P.append(q[:, :2])
            Tl.append((q[:, 2] - gz > .55).astype(float))
        return (np.concatenate(P), np.concatenate(Tl)) if P else (np.empty((0, 2)), np.empty(0))

    results = []
    for i in range(len(wins)):
        for j in range(i + 1, len(wins)):
            wi, wj = wins[i], wins[j]
            if wj['t'] - wi['t'] > 150:
                break
            dh = abs(wrap(wj['yaw'] - wi['yaw']))
            if dh < math.radians(45):
                continue
            for band in ((4., 15.), (15., 35.)):
                for hyp, shift in (('configured_left_antenna', 0.), ('alternative_right_antenna', a.lever_shift)):
                    Pi, Ti = points(wi, band, shift)
                    Pj, Tj = points(wj, band, shift)
                    if len(Pi) < 2000 or len(Pj) < 2000:
                        continue
                    lo = np.maximum(Pi.min(0), Pj.min(0)) - 5
                    hi = np.minimum(Pi.max(0), Pj.max(0)) + 5
                    if np.any(hi - lo < 8):
                        continue
                    W, H = int((hi[0] - lo[0]) / CELL) + 1, int((hi[1] - lo[1]) / CELL) + 1
                    Gi, Gj = grid(Pi, Ti, lo[0], lo[1], W, H), grid(Pj, Tj, lo[0], lo[1], W, H)
                    s, c, c0 = best_shift(Gi, Gj)
                    if s is None:
                        continue
                    results.append(dict(ti=wi['t'], tj=wj['t'], yaw_i=math.degrees(wi['yaw']), yaw_j=math.degrees(wj['yaw']),
                                        band=band, hyp=hyp, shift=s, corr=round(c, 3), corr_zero_shift=None if c0 is None else round(c0, 3)))
    out = dict(method=__doc__, pairs=results)
    for hyp in ('configured_left_antenna', 'alternative_right_antenna'):
        for band in ((4., 15.), (15., 35.)):
            rs = [r for r in results if r['hyp'] == hyp and tuple(r['band']) == band and r['corr'] > .3]
            if len(rs) < 3:
                continue
            # s_ij moves window j onto i: s = R(h_i) b - R(h_j) b  ->  linear in b
            A, y = [], []
            for r in rs:
                hi, hj = math.radians(r['yaw_i']), math.radians(r['yaw_j'])
                Ri = np.array([[math.cos(hi), -math.sin(hi)], [math.sin(hi), math.cos(hi)]])
                Rj = np.array([[math.cos(hj), -math.sin(hj)], [math.sin(hj), math.cos(hj)]])
                A.append(Ri - Rj)
                y.append(r['shift'])
            A, y = np.concatenate(A), np.concatenate(y)
            b, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ b
            mag = [math.hypot(*r['shift']) for r in rs]
            key = '%s_%d_%dm' % (hyp, band[0], band[1])
            out[key] = dict(pairs=len(rs), body_frame_bias_m=dict(forward=round(float(b[0]), 3), left=round(float(b[1]), 3)),
                            residual_rms_m=round(float(np.sqrt(np.mean(resid ** 2))), 3),
                            pair_shift_median_m=round(float(np.median(mag)), 3),
                            corr_median=round(float(np.median([r['corr'] for r in rs])), 3),
                            corr_at_zero_median=round(float(np.median([r['corr_zero_shift'] for r in rs if r['corr_zero_shift'] is not None])), 3))
            print(key, out[key])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
