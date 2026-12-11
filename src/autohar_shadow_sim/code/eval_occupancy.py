"""Impassable occupancy: raw vs previous regularizer (ridge line fitting) vs occupancy regularization
(read-only; derived outputs only).

Rebuilds the planning grid with observation history from a run's saved map deltas (modelled
availability, vehicle ground height from the fused trajectory) and the executed sweep, regularizes the
whole field once with each variant and reports, for the impassable cells and for the 0.20 m keep-out
derived from them: components, specks (< 0.5 m^2), enclosed holes, boundary length per area and area.
"""
import argparse
import copy
import heapq
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from sim_paths import ROOT  # noqa: E402
sys.path.insert(0, str(HERE))
from eval_regularization import CFG, colorize, panel  # noqa: E402  (also sets read-only source paths)
from bindings import read, write  # noqa: E402
from rigid_reference import reference_state  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
import csv  # noqa: E402
import map_regularize as mr  # noqa: E402
import planning_core as pc  # noqa: E402
from run_saved import SavedDeltas  # noqa: E402
from sim_core import SimCore  # noqa: E402

CROPS = [('北边田埂', (60, 92, 156, 116)), ('东北角', (122, 70, 162, 112)), ('东边田埂（北段）', (136, 20, 162, 70)),
         ('南边道路与路外', (30, -40, 150, -4))]


def old_module():
    spec = importlib.util.spec_from_file_location('map_regularize_old', ROOT / 'evidence/map_regularize_before_occupancy_20261031.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(saved, cfg):
    base = read(cfg['base_config'])
    run_cfg = read(saved / 'run_config.json')
    start, end = int(run_cfg['start_ns']), int(run_cfg['end_ns'])
    b = base['video_bounds_m']
    core = SimCore(cfg, base['navigation'], start, [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20], reference_state, Path('/tmp'), None)
    core.log.close()
    core.grid.use_reg = False
    with (saved / 'navigation/trajectory.csv').open() as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        for r in rd:
            core.add_pose(int(r[ix['stamp_ns']]), int(r[ix['chain_id']]), [float(r[ix[k]]) for k in ['imu_e_m', 'imu_n_m', 'imu_u_m']],
                          [float(r[ix[k]]) for k in ['qx', 'qy', 'qz', 'qw']], int(r[ix['emit_receipt_ns']]))
    deltas = SavedDeltas(saved, core)
    tau, gz = start, None
    while tau <= end:
        deltas.feed_until(tau)
        while core.queue and core.queue[0][0] <= tau:
            avail, _, rows, _ = heapq.heappop(core.queue)
            core.grid.apply_delta(rows, (avail - start) / 1e9, gz, core.tall_m)
        pose, _ = core.pose_at(tau)
        if pose is not None:
            gz = pose['z']
            core._executed(pose, (tau - start) / 1e9)
        tau += 100_000_000
    return core.grid, (end - start) / 1e9


def shape_stats(occ, cell):
    comp, n = ndi.label(occ, structure=np.ones((3, 3)))
    sizes = np.bincount(comp.ravel(), minlength=n + 1)[1:] * cell * cell
    holes = ndi.binary_fill_holes(occ) & ~occ
    hcomp, hn = ndi.label(holes)
    edges = int((occ[:, 1:] != occ[:, :-1]).sum() + (occ[1:] != occ[:-1]).sum())
    area = float(occ.sum() * cell * cell)
    return dict(area_m2=round(area, 1), components=int(n), specks_lt_0p5m2=int((sizes < .5).sum()),
                components_lt_2m2=int((sizes < 2.).sum()), holes=int(hn), hole_area_m2=round(float(holes.sum() * cell * cell), 1),
                boundary_m=round(edges * cell, 1), boundary_m_per_m2=round(edges * cell / max(area, 1e-9), 3))


def keepout(occ, cell, clearance=.2):
    r = (clearance + cell / 2) / cell
    R = int(r)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    return ndi.binary_dilation(occ, xx * xx + yy * yy <= r * r + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--saved-run', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(CFG)
    cfg['planning']['map_regularization']['enabled'] = False
    g, t_end = build(Path(a.saved_run), cfg)
    iy, ix = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    raw = g.raw_effective(iy, ix)
    executed = (g.t_sweep > g.t_obs) | (g.t_trav > g.t_obs)
    origin = (g.k0[0] * g.cell, g.k0[1] * g.cell)
    params = CFG['planning']['map_regularization'].get('params')
    old, old_why, _ = old_module().regularize(raw, g.conf, executed, origin, g.cell, params)
    new, new_why, st = mr.regularize(raw, g.conf, executed, origin, g.cell, params, g.ev, g.tall)
    variants = dict(raw=raw, previous_ridge_fitting=old, occupancy_regularized=new)
    report = dict(saved_run=a.saved_run, map_time_s=round(t_end, 1), occupancy_changes=st['occupancy'],
                  impassable={k: shape_stats(v == pc.BLOCKED, g.cell) for k, v in variants.items()},
                  keepout_0p2m={k: shape_stats(keepout(v == pc.BLOCKED, g.cell), g.cell) for k, v in variants.items()},
                  tall_cells=int(g.tall.sum()), raw_layer_modified=False)
    for name, (x0, y0, x1, y1) in CROPS:
        cx0, cy0 = int(x0 / g.cell - g.k0[0]), int(y0 / g.cell - g.k0[1])
        cx1, cy1 = int(x1 / g.cell - g.k0[0]), int(y1 / g.cell - g.k0[1])
        sl = (slice(cy0, cy1), slice(cx0, cx1))
        imgs = [colorize(raw[sl]), colorize(old[sl], old_why[sl]), colorize(new[sl], new_why[sl])]
        scale = max(2, int(520 / max(1, imgs[0].shape[1])))
        panel(imgs, [name + ' · 原始', '原规整（田埂直线拟合）', '新规整（占据规整，不拟合）'], scale, out / ('crop_%s.png' % name),
              '%.0f×%.0f m · 降饱和 = 规整修改的格' % (x1 - x0, y1 - y0))
        report.setdefault('crops', {})[name] = {k: shape_stats(v[sl] == pc.BLOCKED, g.cell) for k, v in variants.items()}
    write(out / 'occupancy_report.json', report)
    print(json.dumps({k: report[k] for k in ('occupancy_changes', 'impassable', 'keepout_0p2m')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
