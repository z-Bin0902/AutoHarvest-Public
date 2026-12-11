"""Synthetic truth worlds for the command-driven closed loop: planning tests without recorded data.

`run_closed_loop.py --world <dir>` reads <dir>/world.npz (key `truth`, uint8 class raster) and <dir>/world.json
(`bounds`, `cell`, `start_pose`; `mission_rice_m2` is recomputed there). The raster is the planning grid
(autohar_planning_core PlanningGrid(bounds), 0.25 m): truth[iy, ix] is the cell whose south-west corner is
((k0[0] + ix) * cell, (k0[1] + iy) * cell), rows run north; classes are the shared codes RICE 0, ROAD 1,
HARVESTED 2, BLOCKED 3, NEVER 255.

Every scenario: crop plots (counter-clockwise polygons, metres) with `gap_m` of bare ground (HARVESTED) between the
crop and a ridge (BLOCKED band `ridge_m` wide, miter offset of the plot outline, per edge if the scenario says so);
neighbouring ground outside the ridges (HARVESTED unless --outside); a road west of the ridges with a ramp (ROAD)
through the ridge to the start; the start pose at the crop edge: on the ramp, on the first outer lane of the first
plot (trailing cutter end overlap_m past the crop boundary, crop on the configured mission side), header front
0.3 m short of the crop.

Perception-noise switches change the world itself (the virtual camera reports it every frame and the plant treats
it as real, so they test the planner on irregular maps, not on flicker): --jagged (crop boundary +-0.5 m),
--specks N (impassable specks of 1-2.25 m^2; smaller ones would be dropped by run_closed_loop as segmentation
noise), --mislabel N (crop patches labelled harvested, bare patches labelled crop).

Usage (data/shadow_sim, after source code/environment.sh):
  $SIM_PY code/synthetic_world.py --list
  $SIM_PY code/synthetic_world.py --scenario a_rect_road --out results/synthetic/a_rect_road [--jagged --specks 6]
  $SIM_PY code/synthetic_world.py --all --out results/synthetic/worlds
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_paths import load_config  # noqa: E402
import planning_core as pc  # noqa: E402   (alias of autohar_planning_core.planning_core)

CLASSES = (pc.RICE, pc.ROAD, pc.HARVESTED, pc.BLOCKED, pc.NEVER)
OUTSIDE = {'harvested': pc.HARVESTED, 'blocked': pc.BLOCKED, 'never': pc.NEVER}
LEAD_M = .3            # header front to the crop at the start


def scenarios(gap_m=3., ridge_m=.75):
    """name -> plots (counter-clockwise; the start lane is edge 0 of plot 0), optional per-edge gaps
    (edge_gap_m: one {edge index: gap} per plot), obstacles (BLOCKED polygons in the crop), openings (polygons
    where a ridge is passable)."""
    rect = [(0, 0), (40, 0), (40, 24), (0, 24)]
    b0 = 30 + 2 * gap_m + ridge_m                       # plot B shares plot A's east ridge
    return {
        'a_rect_road': dict(description='矩形 40×24 m，四周田埂，西侧道路', plots=[rect]),
        'b_l_shape': dict(description='L 形 40×30 m 去掉东北 18×14 m（一个凹角）',
                          plots=[[(0, 0), (40, 0), (40, 16), (22, 16), (22, 30), (0, 30)]]),
        'c_two_plots': dict(description='两块 30×20 m 田共用一道田埂，埂北段 7 m 可通行缺口',
                            plots=[[(0, 0), (30, 0), (30, 20), (0, 20)], [(b0, 0), (b0 + 30, 0), (b0 + 30, 20), (b0, 20)]],
                            openings=[[(30 + gap_m - .5, 14), (30 + gap_m + ridge_m + .5, 14),
                                       (30 + gap_m + ridge_m + .5, 21), (30 + gap_m - .5, 21)]]),
        'd_narrow_headland': dict(description='矩形 40×24 m，作物东端外 1.0 m 即田埂（窄地头）', plots=[rect],
                                  edge_gap_m=[{1: 1.0}]),
        'e_obstacle': dict(description='矩形 40×24 m，作物中 2×2 m 不可通行障碍', plots=[rect],
                           obstacles=[[(21, 11), (23, 11), (23, 13), (21, 13)]]),
        'f_polygon': dict(description='不规则六边形（斜边、非直角）',
                          plots=[[(0, 0), (36, -5), (47, 10), (40, 29), (15, 33), (3, 22)]]),
    }


def signed_area(poly):
    p = np.asarray(poly, float)
    return .5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def offset(poly, dist):
    """Miter offset of a counter-clockwise polygon: edge i (p[i] -> p[i+1]) moved outward by dist[i] metres."""
    p = np.asarray(poly, float)
    d = np.roll(p, -1, 0) - p
    d /= np.linalg.norm(d, axis=1)[:, None]
    q = p + np.column_stack([d[:, 1], -d[:, 0]]) * np.asarray(dist, float)[:, None]   # right normal = outward
    out = []
    for i in range(len(p)):
        a = np.column_stack([d[i - 1], -d[i]])
        if abs(np.linalg.det(a)) < 1e-9:
            out.append(q[i])
        else:
            out.append(q[i - 1] + np.linalg.solve(a, q[i] - q[i - 1])[0] * d[i - 1])
    return np.asarray(out)


def inside(poly, X, Y):
    """Even-odd point-in-polygon test of the cell centres X, Y."""
    p = np.asarray(poly, float)
    res = np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, 0)):
        if y0 == y1:
            continue
        res ^= ((y0 > Y) != (y1 > Y)) & (X < x0 + (Y - y0) * (x1 - x0) / (y1 - y0))
    return res


def box(pose, x0, x1, y0, y1, X, Y):
    """Cells inside the vehicle-frame rectangle [x0, x1] x [y0, y1] at pose."""
    rel = pc.to_vehicle(pose, np.stack([X, Y], -1))
    return (rel[..., 0] >= x0) & (rel[..., 0] <= x1) & (rel[..., 1] >= y0) & (rel[..., 1] <= y1)


def disc(cx, cy, r, X, Y):
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r * r


def vehicle_geometry(cfg):
    return json.loads(Path(cfg['base_config']).read_text())['navigation']['vehicle_geometry']


def build(name, gap_m=3., ridge_m=.75, road_m=5., outside='harvested', jagged=False, specks=0, mislabel=0, seed=0,
          margin_m=20., cfg=None, vehicle=None):
    """-> truth (uint8, planning-grid raster), info (world.json content)."""
    cfg = cfg or load_config()
    geom = pc.Geometry(vehicle or vehicle_geometry(cfg))
    sc = scenarios(gap_m, ridge_m)[name]
    side = int(cfg['mission']['crop_side'])
    overlap = float(cfg['planning']['overlap_m'])
    clearance = pc.boundary_clearance(cfg, geom)
    plots = [np.asarray(p, float) for p in sc['plots']]
    assert all(signed_area(p) > 0 for p in plots), 'plots must be counter-clockwise'
    gaps = []
    for i, p in enumerate(plots):
        g = np.full(len(p), gap_m)
        for e, v in (sc.get('edge_gap_m') or [{}] * len(plots))[i].items():
            g[e] = v
        gaps.append(g)
    inner = [offset(p, g) for p, g in zip(plots, gaps)]
    outer = [offset(p, g + ridge_m) for p, g in zip(plots, gaps)]
    allpts = np.vstack(outer)
    (x0, y0), (x1, y1) = allpts.min(0), allpts.max(0)
    road = (x0 - road_m, y0 - 5., x0, y1 + 5.)
    bounds = [math.floor(road[0] - margin_m), math.floor(road[1] - margin_m),
              math.ceil(x1 + margin_m), math.ceil(road[3] + margin_m)]
    grid = pc.PlanningGrid(bounds)
    c = grid.cell
    X, Y = np.meshgrid((grid.k0[0] + np.arange(grid.shape[1]) + .5) * c, (grid.k0[1] + np.arange(grid.shape[0]) + .5) * c)

    truth = np.full(grid.shape, OUTSIDE[outside], np.uint8)
    truth[(X >= road[0]) & (X <= road[2]) & (Y >= road[1]) & (Y <= road[3])] = pc.ROAD
    interior = np.zeros(grid.shape, bool)
    ridge = np.zeros(grid.shape, bool)
    for pi, po in zip(inner, outer):
        a = inside(pi, X, Y)
        interior |= a
        ridge |= inside(po, X, Y) & ~a
    ridge &= ~interior                                    # a shared ridge never cuts into the neighbouring plot
    truth[interior] = pc.HARVESTED
    truth[ridge] = pc.BLOCKED
    for op in sc.get('openings', []):
        m = inside(op, X, Y) & (truth == pc.BLOCKED)
        truth[m] = pc.HARVESTED
    crop = np.zeros(grid.shape, bool)
    for p in plots:
        crop |= inside(p, X, Y)
    obstacle = np.zeros(grid.shape, bool)
    for ob in sc.get('obstacles', []):
        obstacle |= inside(ob, X, Y)
    rng = np.random.default_rng(seed)
    if jagged:
        # crop boundary moved by a smooth random displacement (sigma 1 m), 2 sigma = 0.5 m, clipped to +-0.5 m
        f = ndi.gaussian_filter(rng.standard_normal(grid.shape), 1. / c)
        f = np.clip(f / f.std() * .25, -.5, .5)
        sd = np.where(crop, ndi.distance_transform_edt(crop) * c - c / 2, -(ndi.distance_transform_edt(~crop) * c - c / 2))
        crop = (sd > -f) & ndi.binary_erosion(interior, iterations=1)
    truth[crop] = pc.RICE
    truth[obstacle] = pc.BLOCKED

    # start: first outer lane of plot 0 (edge 0 counter-clockwise for crop on the left, mirrored for the right)
    p = plots[0]
    v0, v1 = p[0], (p[1] if side > 0 else p[-1])
    d = (v1 - v0) / np.linalg.norm(v1 - v0)
    nl = np.array([-d[1], d[0]])
    xy = v0 + nl * geom.edge_offset(side, overlap) - d * (geom.header_front + LEAD_M)
    start = (float(xy[0]), float(xy[1]), math.atan2(d[1], d[0]))
    fx0, fx1 = geom.body[0], geom.header[1]
    fy0, fy1 = min(geom.body[2], geom.header[2]), max(geom.body[3], geom.header[3])
    m = clearance + .3
    foot = box(start, fx0 - .1, fx1 + .1, fy0 - .1, fy1 + .1, X, Y)
    cleared = foot & (truth == pc.RICE)                   # crop under the parked vehicle (obtuse start corner)
    truth[cleared] = pc.HARVESTED
    # ramp: the footprint plus margin, extended backwards until its tail lies on the road
    for tail in np.arange(0., 30., .5):
        back = box(start, fx0 - m - tail - .5, fx0 - m - tail, fy0 - m, fy1 + m, X, Y)
        if back.any() and (truth[back] == pc.ROAD).mean() > .5:
            break
    ramp = box(start, fx0 - m - tail, fx1 + m, fy0 - m, fy1 + m, X, Y) & (truth != pc.RICE)
    truth[ramp] = pc.ROAD
    footprint = pc.to_world(start, np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]))

    keep_clear = disc(start[0], start[1], 12., X, Y) | ramp
    noise = {}
    if specks:
        cand = np.flatnonzero((truth == pc.RICE) & ~keep_clear)
        placed = []
        for k in rng.choice(cand, size=min(specks, len(cand)), replace=False):
            iy, ix = np.unravel_index(k, grid.shape)
            s = int(rng.integers(4, 7))                   # 4..6 cells square = 1..2.25 m^2
            truth[iy:iy + s, ix:ix + s] = pc.BLOCKED
            placed.append([round(float(X[iy, ix]), 2), round(float(Y[iy, ix]), 2), s * c])
        noise['specks'] = placed
    if mislabel:
        patches = []
        bare = interior & (truth == pc.HARVESTED) & ~keep_clear & ~ndi.binary_dilation(truth == pc.BLOCKED, iterations=2)
        for i in range(mislabel):
            to_open = i % 2 == 0
            cand = np.flatnonzero((truth == pc.RICE) & ~keep_clear if to_open else bare)
            if not len(cand):
                continue
            iy, ix = np.unravel_index(rng.choice(cand), grid.shape)
            r = float(rng.uniform(.75, 1.5))
            m_ = disc(X[iy, ix], Y[iy, ix], r, X, Y)
            m_ &= (truth == pc.RICE) if to_open else bare
            truth[m_] = pc.HARVESTED if to_open else pc.RICE
            patches.append(dict(kind='crop_as_harvested' if to_open else 'bare_as_crop',
                                xy=[round(float(X[iy, ix]), 2), round(float(Y[iy, ix]), 2)], r_m=round(r, 2)))
        noise['mislabel'] = patches
    if jagged:
        noise['jagged_m'] = .5

    a = c * c
    rice_m2 = float((truth == pc.RICE).sum() * a)
    info = dict(bounds=bounds, start_pose=list(start), cell=c, k0=grid.k0.tolist(), mission_rice_m2=rice_m2,
                impassable_m2=float((truth == pc.BLOCKED).sum() * a), road_m2=float((truth == pc.ROAD).sum() * a),
                scenario=name, description=sc['description'], source='synthetic_world.py %s' % name,
                params=dict(gap_m=gap_m, ridge_m=ridge_m, road_m=road_m, outside=outside, margin_m=margin_m,
                            edge_gap_m=sc.get('edge_gap_m'), crop_side=side, overlap_m=overlap,
                            jagged=jagged, specks=specks, mislabel=mislabel, seed=seed),
                plots=[q.round(3).tolist() for q in plots], ridge_inner=[q.round(3).tolist() for q in inner],
                obstacles=sc.get('obstacles', []), openings=sc.get('openings', []), noise=noise,
                start_footprint=footprint.round(3).tolist(), start_cleared_m2=float(cleared.sum() * a), ramp_tail_m=float(tail),
                suggested_duration_s=int(min(5400, max(1800, round(4. * rice_m2 / 100) * 100))))
    return truth, info


def write_world(out, truth, info):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'world.npz', truth=truth, k0=np.asarray(info['k0']), cell=info['cell'])
    (out / 'world.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    pal = np.zeros((256, 3), np.uint8)
    for k, v in pc.CLASS_RGB.items():
        pal[k] = v
    s = 3
    img = Image.fromarray(np.repeat(np.repeat(pal[truth][::-1], s, 0), s, 1))
    k0, c, H = info['k0'], info['cell'], truth.shape[0]
    ImageDraw.Draw(img).polygon([((u / c - k0[0]) * s, (H - (v / c - k0[1])) * s) for u, v in info['start_footprint']],
                                outline=(255, 255, 255))
    img.save(out / 'world.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scenario', choices=sorted(scenarios()))
    ap.add_argument('--all', action='store_true', help='every scenario into --out/<name>')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--gap-m', type=float, default=3., help='bare ground between crop and ridge')
    ap.add_argument('--ridge-m', type=float, default=.75, help='ridge (BLOCKED band) width, 0.5-1 m')
    ap.add_argument('--road-m', type=float, default=5.)
    ap.add_argument('--outside', choices=sorted(OUTSIDE), default='harvested', help='ground beyond the ridges')
    ap.add_argument('--jagged', action='store_true', help='crop boundary +-0.5 m')
    ap.add_argument('--specks', type=int, default=0, help='impassable specks (1-2.25 m^2) in the crop')
    ap.add_argument('--mislabel', type=int, default=0, help='mislabelled patches (alternating crop->harvested, bare->crop)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.list:
        for k, v in sorted(scenarios(a.gap_m, a.ridge_m).items()):
            print('%-18s %s' % (k, v['description']))
        return
    names = sorted(scenarios()) if a.all else [a.scenario]
    if not a.out or names == [None]:
        ap.error('--out and --scenario or --all are required')
    cfg = load_config()
    for n in names:
        truth, info = build(n, a.gap_m, a.ridge_m, a.road_m, a.outside, a.jagged, a.specks, a.mislabel, a.seed, cfg=cfg)
        out = Path(a.out) / n if a.all else Path(a.out)
        write_world(out, truth, info)
        print('%-18s %s  crop %.0f m2  impassable %.0f m2  grid %dx%d  start (%.2f, %.2f, %.1f deg)' % (
            n, out, info['mission_rice_m2'], info['impassable_m2'], truth.shape[1], truth.shape[0],
            info['start_pose'][0], info['start_pose'][1], math.degrees(info['start_pose'][2])))


if __name__ == '__main__':
    main()
