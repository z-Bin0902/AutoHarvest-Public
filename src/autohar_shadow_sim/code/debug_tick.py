"""Replay a saved full run up to one tick and print the edge/boundary decision internals (read-only)."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
sys.argv, T0, T1 = sys.argv[:1], float(sys.argv[1]), float(sys.argv[2])
import run_saved as rs
import planning_core as pc
from rigid_reference import reference_state
saved = Path(rs.ROOT / 'results/full_20261030T090333Z')
base = rs.read(rs.CFG['base_config']); run_cfg = rs.read(saved / 'run_config.json'); start = int(run_cfg['start_ns'])
b = base['video_bounds_m']; bounds = [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20]
out = Path('/tmp/debug_tick'); out.mkdir(exist_ok=True)
core = rs.SimCore(rs.CFG, base['navigation'], start, bounds, reference_state, out)
with (saved / 'navigation/trajectory.csv').open() as f:
    rd = csv.reader(f); head = next(rd); ix = {k: i for i, k in enumerate(head)}
    for r in rd:
        core.add_pose(int(r[ix['stamp_ns']]), int(r[ix['chain_id']]), [float(r[ix[k]]) for k in ['imu_e_m', 'imu_n_m', 'imu_u_m']],
                      [float(r[ix[k]]) for k in ['qx', 'qy', 'qz', 'qw']], int(r[ix['emit_receipt_ns']]))
with (saved / 'navigation/pose_quality.jsonl').open() as f:
    for line in f:
        q = json.loads(line); core.add_quality(int(q['stamp_ns']), q.get('map_eligible', False), q.get('reason', ''))
deltas = rs.SavedDeltas(saved, core)
tau = start + int(T0 * 1e9)
while tau <= start + int(T1 * 1e9):
    deltas.feed_until(tau); row = core.tick(tau); tau += 100_000_000
pl, g = core.planner, core.geom
pose, _ = core.pose_at(tau - 100_000_000)
P = (pose['x'], pose['y'], pose['yaw'])
print('state', row['state'], row['reason']); print('bnd', row['bnd'])
print('escape', pl.escape, 'floor', pl.floor, 'overlap now', int(pl.hard.overlap([P], g.keepout_pts)[0]), 'pts', len(g.keepout_pts))
e, _ = pc.detect_edge(core.grid, P, rs.CFG, g, pl.edge_prior)
print('edge', None if not e else dict(a=round(e['a'], 2), b=round(e['b'], 3), x_end=e['x_end'], x_vis=e['x_vis'], x_block=e['x_block']))
if e:
    path, off = pl._edge_path(P, e)
    print('edge path boundary', path[0]['boundary'], 'len', round(float(path[0]['s'][-1]), 2))
    xs = np.arange(0., 25., .2); tgt = e['a'] + e['b'] * xs + off
    st, need, ok = pl._boundary_shift(P, xs, tgt, e['side'])
    print('stations ok', ok.astype(int).tolist()); print('need', np.round(need, 1).tolist())
    # what blocks the first failing station
    j = int(np.argmin(ok)) if not ok.all() else None
    if j is not None:
        for d in (0., .5, 1., 1.5, -.5):
            w = pc.to_world(P, np.array([[st[j], np.interp(st[j], xs, tgt) + d]]))
            X, Y = pc.place(np.column_stack([w, [P[2] + math.atan(e['b'])]]), g.keepout_pts)
            f, bl, sd = pl.hard.masks(X, Y)
            print(' station', st[j], 'shift', d, 'forbidden pts', int(f.sum()), 'impassable pts', int(bl.sum()))
