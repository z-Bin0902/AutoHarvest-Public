"""Before/after evaluation of map regularization on the full-session map (derived outputs only).

Rebuilds the planning grid from a run's saved map deltas (their modelled availability) and the executed
sweep along the fused trajectory, then regularizes the whole field once and writes images + statistics.
"""
import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from sim_paths import ROOT, load_config  # noqa: E402
CFG = load_config()
sys.path.insert(0, str(Path(CFG['base_root']) / 'code'))
sys.path.insert(0, str(HERE))
from bindings import read, write  # noqa: E402
from rigid_reference import reference_state  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
import heapq  # noqa: E402
import map_regularize as mr  # noqa: E402
import planning_core as pc  # noqa: E402
from run_saved import SavedDeltas  # noqa: E402
from sim_core import SimCore  # noqa: E402

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
REASON_RGB = {mr.ISLAND: (255, 120, 60), mr.VOTE: (255, 220, 90), mr.RIDGE: (235, 60, 200), mr.EDGE: (90, 200, 255),
              mr.HOLE: (170, 170, 170)}
CROPS = [('北边田埂与收获车道', (60, 92, 156, 116)), ('东北角', (122, 70, 162, 112)),
         ('东边北行收获段', (128, -10, 166, 64)), ('南边东行段', (30, -36, 150, -4))]


def build(saved, cfg):
    base = read(cfg['base_config'])
    run_cfg = read(saved / 'run_config.json')
    start, end = int(run_cfg['start_ns']), int(run_cfg['end_ns'])
    b = base['video_bounds_m']
    core = SimCore(cfg, base['navigation'], start, [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20],
                   reference_state, Path('/tmp'), None)
    core.log.close()
    core.grid.use_reg = False
    with (saved / 'navigation/trajectory.csv').open() as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        for r in rd:
            core.add_pose(int(r[ix['stamp_ns']]), int(r[ix['chain_id']]), [float(r[ix[k]]) for k in ['imu_e_m', 'imu_n_m', 'imu_u_m']],
                          [float(r[ix[k]]) for k in ['qx', 'qy', 'qz', 'qw']], int(r[ix['emit_receipt_ns']]))
    deltas = SavedDeltas(saved, core)
    tau = start
    while tau <= end:
        deltas.feed_until(tau)
        while core.queue and core.queue[0][0] <= tau:
            avail, _, rows, _ = heapq.heappop(core.queue)
            core.grid.apply_delta(rows, (avail - start) / 1e9)
        pose, _ = core.pose_at(tau)
        if pose is not None:
            core._executed(pose, (tau - start) / 1e9)
            core.trail.append((pose['x'], pose['y']))
        core.prev_pose = pose
        tau += 100_000_000
    return core, (end - start) / 1e9


def colorize(lab, reason=None):
    pal = np.zeros((256, 3), np.uint8)
    for k, v in pc.CLASS_RGB.items():
        pal[k] = v
    rgb = pal[lab]
    if reason is not None:
        m = reason != 0
        rgb[m] = (rgb[m].astype(np.uint16) * 11 // 20 + 58).astype(np.uint8)
    return rgb[::-1]   # north up


def panel(images, titles, scale, out, note):
    h = max(i.shape[0] for i in images) * scale
    w = sum(i.shape[1] for i in images) * scale + 20 * (len(images) - 1)
    canvas = Image.new('RGB', (w + 40, h + 96), (11, 19, 33))
    d = ImageDraw.Draw(canvas)
    f = ImageFont.truetype(FONT, 22)
    s = ImageFont.truetype(FONT, 15)
    x = 20
    for im, t in zip(images, titles):
        big = cv2.resize(im, (im.shape[1] * scale, im.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(big), (x, 52))
        d.text((x, 14), t, font=f, fill=(237, 243, 250))
        x += big.shape[1] + 20
    legend = [(pc.RICE, '未收水稻'), (pc.HARVESTED, '已收获'), (pc.SWEPT, '执行扫掠'), (pc.ROAD, '道路'), (pc.BLOCKED, '不可通行'),
              (pc.UNKNOWN, '未知/冲突')]
    lx = 20
    for k, n in legend:
        d.rectangle((lx, h + 64, lx + 14, h + 78), fill=pc.CLASS_RGB[k])
        d.text((lx + 20, h + 61), n, font=s, fill=(220, 228, 236))
        lx += 110
    d.text((lx + 10, h + 61), note, font=s, fill=(163, 181, 202))
    canvas.save(out)


def roughness(lab, cell):
    rice = lab == pc.RICE
    opened = np.isin(lab, (pc.HARVESTED, pc.ROAD, pc.SWEPT, pc.TRAVERSED))
    edge = (rice[:, 1:] & opened[:, :-1]).sum() + (rice[:, :-1] & opened[:, 1:]).sum() + \
           (rice[1:] & opened[:-1]).sum() + (rice[:-1] & opened[1:]).sum()
    return int(edge)


def fragments(lab, k, min_m2, cell):
    comp, n = ndi.label(lab == k, structure=np.ones((3, 3)))
    if not n:
        return 0, 0
    sizes = np.bincount(comp.ravel())[1:] * cell * cell
    return int(n), int((sizes >= min_m2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--saved-run', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(CFG)
    cfg['planning']['map_regularization']['enabled'] = False
    t0 = time.monotonic()
    core, t_end = build(Path(args.saved_run), cfg)
    g = core.grid
    build_s = time.monotonic() - t0
    iy, ix = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    raw = g.raw_effective(iy, ix)
    executed = (g.t_sweep > g.t_obs) | (g.t_trav > g.t_obs)
    origin = (g.k0[0] * g.cell, g.k0[1] * g.cell)
    t1 = time.monotonic()
    reg, reason, stats = mr.regularize(raw, g.conf, executed, origin, g.cell, CFG['planning']['map_regularization'].get('params'))
    whole_s = time.monotonic() - t1
    seen = np.argwhere(~pc.NOT_KNOWN_LUT[raw])
    lo, hi = seen.min(0) - 8, seen.max(0) + 8
    crop = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
    reason_rgb = colorize(raw)
    rr = reason[::-1].copy()
    for k, c in REASON_RGB.items():
        reason_rgb[rr == k] = c
    full = [colorize(raw)[::-1][crop][::-1], colorize(reg, reason)[::-1][crop][::-1], reason_rgb[::-1][crop][::-1]]
    panel(full, ['原始在线语义地图（全程最终状态）', '规整后（降饱和 = 推断修改）', '修改原因'], 1, out / 'field_before_after.png',
          '品红 田埂连续化 · 蓝 边界拟合 · 橙 小斑块 · 黄 邻域多数 · 灰 空洞填补')
    crops = []
    for name, (x0, y0, x1, y1) in CROPS:
        cx0, cy0 = int((x0 / g.cell) - g.k0[0]), int((y0 / g.cell) - g.k0[1])
        cx1, cy1 = int((x1 / g.cell) - g.k0[0]), int((y1 / g.cell) - g.k0[1])
        sl = (slice(cy0, cy1), slice(cx0, cx1))
        a, b = colorize(raw[sl]), colorize(reg[sl], reason[sl])
        rimg = colorize(raw[sl])
        rs = reason[sl][::-1]
        for k, c in REASON_RGB.items():
            rimg[rs == k] = c
        scale = max(2, int(560 / max(1, a.shape[1])))
        fn = out / ('crop_%d.png' % len(crops))
        panel([a, b, rimg], [name + ' · 原始', '规整后', '修改原因'], scale, fn, '%.0f×%.0f m，0.25 m 栅格' % (x1 - x0, y1 - y0))
        crops.append(dict(name=name, bounds_m=[x0, y0, x1, y1], file=fn.name,
                          changed=int((reason[sl] != 0).sum()), by_reason={mr.REASONS[k]: int((reason[sl] == k).sum()) for k in mr.REASONS}))
    area = g.cell ** 2
    report = dict(
        saved_run=args.saved_run, map_time_s=round(t_end, 1), build_s=round(build_s, 1), whole_field_regularize_s=round(whole_s, 2),
        observed_cells=int((~pc.NOT_KNOWN_LUT[raw]).sum()), changed_cells=int((reason != 0).sum()),
        changed_by_reason={mr.REASONS[k]: dict(cells=int((reason == k).sum()), m2=round(float((reason == k).sum() * area), 1)) for k in mr.REASONS},
        executed_cells_kept=int(executed.sum()),
        components=dict(before=stats['components_before'], after=stats['components_after']),
        impassable_fragments_ge_1m2=dict(before=fragments(raw, pc.BLOCKED, 1.0, g.cell)[1], after=fragments(reg, pc.BLOCKED, 1.0, g.cell)[1]),
        harvested_islands_lt_1p5m2_inside_rice=dict(
            before=int(sum(1 for s in np.bincount(ndi.label(np.isin(raw, (pc.HARVESTED,)), np.ones((3, 3)))[0].ravel())[1:] if s * area < 1.5)),
            after=int(sum(1 for s in np.bincount(ndi.label(np.isin(reg, (pc.HARVESTED,)), np.ones((3, 3)))[0].ravel())[1:] if s * area < 1.5))),
        rice_opened_boundary_cell_edges=dict(before=roughness(raw, g.cell), after=roughness(reg, g.cell)),
        ridges=stats['ridges'], ridges_rejected=stats['ridges_rejected'], edges=stats['edges'][:40], edge_count=len(stats['edges']), crops=crops,
        raw_layer_modified=False)
    write(out / 'regularization_report.json', report)
    print(json.dumps({k: report[k] for k in ['map_time_s', 'whole_field_regularize_s', 'observed_cells', 'changed_cells',
                                             'changed_by_reason', 'components', 'impassable_fragments_ge_1m2',
                                             'harvested_islands_lt_1p5m2_inside_rice', 'rice_opened_boundary_cell_edges',
                                             'edge_count']}, ensure_ascii=False, indent=1))
    print('ridges kept', len(report['ridges']), [(r['length_m'], r['width_m'], r['coverage'], r['band_density'], r['flank_density']) for r in report['ridges']])
    print('ridges rejected', len(report['ridges_rejected']), [(r['length_m'], r['coverage'], r['band_density'], r['flank_density']) for r in report['ridges_rejected']])


if __name__ == '__main__':
    main()
