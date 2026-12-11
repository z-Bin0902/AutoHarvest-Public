"""Command-driven closed loop on a world built from the recorded perception (no recorded motion).

1. World: the 20261008 recording's own semantic map (saved planar deltas, LiDAR heights, executed sweep of the
   recorded harvester) -> per-cell truth: RICE where standing crop was observed (>= 2 reports, before the
   recorded cutter passed), impassable = the final occupancy-regularized impassable cells, ROAD, else
   HARVESTED/open; crop fields the recorded harvester never entered are taken out of the mission (impassable).
2. Loop: the shared vehicle loop (autohar_planning_core WalkingCore, whole-field mission, identical to the
   runtime) starts from the recorded start pose with an EMPTY map. A virtual camera reveals truth cells in its
   footprint (4-30 m ahead, +-35 deg) as native-style planar deltas with class heights, available after the
   measured perception latency. Commands drive an ideal dual-track plant; the cutter turns truth RICE into
   HARVESTED, the body over standing crop counts as crushed. The map starts with the truth within 12 m of the
   start pose and, with --start-time, every cell the recorded perception had mapped by then (the vehicle drove
   in under recorded control and autonomy takes over; the camera cannot see the ground nearer than 4 m).
3. Outputs: trajectory/phases/commands (ticks.jsonl), summary.json, top-down video.
Read-only inputs; nothing is sent to any vehicle.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# py_trees (whole-field mission tree) needs pydot from the system Python; appended after the runtime's packages
sys.path.append('/usr/lib/python3/dist-packages')
from sim_paths import ROOT, load_config  # noqa: E402
CFG = load_config()
sys.path.insert(0, str(Path(CFG['base_root']) / 'code'))
sys.path.insert(0, str(HERE))
import csv  # noqa: E402
import heapq  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from bindings import read, write  # noqa: E402
from rigid_reference import reference_state  # noqa: E402
import planning_core as pc  # noqa: E402   (alias of autohar_planning_core.planning_core)
import map_regularize as mr  # noqa: E402
from autohar_planning_core.walking import WalkingCore  # noqa: E402
from run_saved import SavedDeltas  # noqa: E402
from sim_core import SimCore  # noqa: E402

CLASS_Z = {pc.RICE: 1.0, pc.HARVESTED: .25, pc.ROAD: .6, pc.BLOCKED: .6}


# ------------------------------------------------------------------ world from the recording
def build_world(saved, cfg, out):
    base = read(cfg['base_config'])
    run_cfg = read(saved / 'run_config.json')
    start, end = int(run_cfg['start_ns']), int(run_cfg['end_ns'])
    b = base['video_bounds_m']
    bounds = [b[0] - 10, b[1] - 10, b[2] + 10, b[3] + 10]
    core = SimCore(cfg, base['navigation'], start, bounds, reference_state, out, None)
    core.log.close()
    with (saved / 'navigation/trajectory.csv').open() as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        for r in rd:
            core.add_pose(int(r[ix['stamp_ns']]), int(r[ix['chain_id']]), [float(r[ix[k]]) for k in ['imu_e_m', 'imu_n_m', 'imu_u_m']],
                          [float(r[ix[k]]) for k in ['qx', 'qy', 'qz', 'qw']], int(r[ix['emit_receipt_ns']]))
    g = pc.PlanningGrid(bounds)
    g.height_cfg = cfg['planning'].get('height_consistency')
    rice_n = np.zeros(g.shape, np.int16)
    first_rice = np.full(g.shape, np.inf, np.float32)
    first_cut = np.full(g.shape, np.inf, np.float32)
    deltas = SavedDeltas(saved, core)
    tau, gz, start_pose, prev = start, None, None, None
    geom = core.geom
    while tau <= end:
        deltas.feed_until(tau)
        t = (tau - start) / 1e9
        while core.queue and core.queue[0][0] <= tau:
            _, _, rows, _ = heapq.heappop(core.queue)
            a = rows[(rows['layer'] == 1) & (rows['active'] == 1) & (rows['semantic'] == pc.RICE)]
            kx, ky = a['kx'] - g.k0[0], a['ky'] - g.k0[1]
            ok = (kx >= 0) & (ky >= 0) & (kx < g.shape[1]) & (ky < g.shape[0])
            np.add.at(rice_n, (ky[ok], kx[ok]), 1)
            first_rice[ky[ok], kx[ok]] = np.minimum(first_rice[ky[ok], kx[ok]], t)
            g.apply_delta(rows, t, gz, 1.4)
        pose, _ = core.pose_at(tau)
        if pose is not None:
            gz = pose['z']
            p = (pose['x'], pose['y'], pose['yaw'])
            if start_pose is None and pose['quality_ok']:
                start_pose = p
            if prev is not None and math.hypot(p[0] - prev[0], p[1] - prev[1]) < 1.:
                fwd = (p[0] - prev[0]) * math.cos(p[2]) + (p[1] - prev[1]) * math.sin(p[2])
                if fwd > .01:
                    w = pc.to_world(p, geom.cut_line)
                    cx, cy, ok = g.index(w[:, 0], w[:, 1])
                    first_cut[cy[ok], cx[ok]] = np.minimum(first_cut[cy[ok], cx[ok]], t)
            prev = p
        tau += 100_000_000
    iy, ix = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    raw = g.raw_effective(iy, ix)
    executed = np.isfinite(first_cut)
    origin = (g.k0[0] * g.cell, g.k0[1] * g.cell)
    reg, _, _ = mr.regularize(raw, g.conf, executed, origin, g.cell, cfg['planning']['map_regularization'].get('params'), g.ev, g.tall)
    truth = np.full(g.shape, pc.NEVER, np.uint8)
    observed = raw != pc.NEVER
    truth[observed] = pc.HARVESTED
    truth[observed & (reg == pc.ROAD)] = pc.ROAD
    rice = (rice_n >= 2) & (first_rice < first_cut) & (reg != pc.BLOCKED)
    # crop fields the recorded harvester worked in (crop within 6 m of its cut) are the mission; crop fields it
    # never came near are out of scope (impassable), so the mission does not wander into other farmers' fields
    comp, n = ndi.label(rice, structure=np.ones((3, 3)))
    r = int(round(6. / g.cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    near_cut = ndi.binary_dilation(executed, structure=xx * xx + yy * yy <= r * r)
    touched = np.unique(comp[near_cut & (comp > 0)])
    mission = np.isin(comp, touched[touched > 0])
    truth[rice & mission] = pc.RICE
    truth[rice & ~mission] = pc.BLOCKED
    truth[reg == pc.BLOCKED] = pc.BLOCKED
    info = dict(bounds=bounds, start_pose=start_pose, cell=g.cell, k0=g.k0.tolist(),
                mission_rice_m2=float((truth == pc.RICE).sum() * g.cell ** 2),
                out_of_scope_crop_m2=float((rice & ~mission).sum() * g.cell ** 2),
                impassable_m2=float((truth == pc.BLOCKED).sum() * g.cell ** 2),
                recorded_cut_m2=float(executed.sum() * g.cell ** 2), source=str(saved))
    np.savez_compressed(out / 'world.npz', truth=truth, k0=g.k0, cell=g.cell, rice=rice, executed=executed, regularized=reg,
                        first_cut=first_cut)
    rgb = PALETTE[truth][::-1]
    cv2.imwrite(str(out / 'world.png'), rgb)
    write(out / 'world.json', info)
    return truth, info, geom, base['navigation']['vehicle_geometry']


def observed_by(saved, t_start):
    """Planar cells the recorded perception had mapped (modelled availability) by recording time t_start."""
    run_cfg = read(saved / 'run_config.json')
    start = int(run_cfg['start_ns'])
    avail = {}
    with (saved / 'frames.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r.get('mapped') and r.get('available_ns'):
                avail[r['source_stamp_ns']] = (int(r['available_ns']) - start) / 1e9
    cells = []
    for fn in sorted((saved / 'deltas').glob('*.npz')):
        z = np.load(fn)
        rec, stamps, counts = z['records'], z['stamps'], z['counts']
        av = z['available_ns'] if 'available_ns' in z.files else None
        off = np.r_[0, np.cumsum(counts)]
        for i, s in enumerate(stamps):
            t = (int(av[i]) - start) / 1e9 if av is not None else avail.get(int(s), 1e9)
            if t > t_start:
                continue
            rows = rec[off[i]:off[i + 1]]
            rows = rows[(rows['layer'] == 1) & (rows['active'] == 1) & (rows['semantic'] < 4)]
            cells.append(np.column_stack([rows['kx'], rows['ky']]))
    return np.unique(np.concatenate(cells), axis=0) if cells else np.zeros((0, 2), int)


def fill_unobserved(truth, cell, large_m2=50.):
    """Unobserved cells enclosed by observed ground. The recording harvested the field from the outside in for
    37 minutes and never looked into its middle: large enclosed holes are assumed standing crop (stated in the
    summary); small observation gaps take the nearest observed class."""
    seen = truth != pc.NEVER
    holes = ndi.binary_fill_holes(seen) & ~seen
    lab, n = ndi.label(holes)
    sizes = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell
    big = (sizes > large_m2)
    big[0] = False
    filled = truth.copy()
    filled[big[lab]] = pc.RICE
    small = holes & ~big[lab]
    if small.any():
        _, (iy, ix) = ndi.distance_transform_edt(~seen, return_indices=True)
        filled[small] = truth[iy[small], ix[small]]
    return filled, float(big[lab].sum() * cell * cell), float(small.sum() * cell * cell)


def drop_noise_specks(truth, cell, max_m2=1.0):
    """Isolated impassable specks (< max_m2, not part of a ridge/ditch) are segmentation noise in the recorded
    map; as static world truth the virtual camera would report them identically every frame and the map's
    observation history would confirm them, unlike real flickering noise. They take the surrounding class."""
    blk = truth == pc.BLOCKED
    lab, n = ndi.label(blk, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell
    small = (sizes < max_m2)
    small[0] = False
    noise = small[lab]
    if noise.any():
        _, (iy, ix) = ndi.distance_transform_edt(blk, return_indices=True)
        truth = truth.copy()
        truth[noise] = truth[iy[noise], ix[noise]]
    return truth, int(small.sum()), float(noise.sum() * cell * cell)


# ------------------------------------------------------------------ virtual camera
class Camera:
    def __init__(self, grid, truth, cfg):
        c = cfg.get('closed_loop', {})
        self.r0, self.r1 = c.get('camera_min_m', 4.), c.get('camera_max_m', 30.)
        self.half = math.radians(c.get('camera_half_fov_deg', 35.))
        self.latency = c.get('perception_latency_s', .45)
        self.period = c.get('perception_period_s', .2)
        self.grid, self.truth = grid, truth
        self.queue, self.last = [], -1e9

    def seed(self, t, pose, ground, radius, cells=None):
        """Map already built while the vehicle drove to its start point: truth within `radius` (all around)
        and, when given, every cell the recorded perception had mapped by then (kx, ky)."""
        self.observe(t, pose, ground, radius_all=radius)
        if cells is not None and len(cells):
            g = self.grid
            cx, cy = cells[:, 0] - g.k0[0], cells[:, 1] - g.k0[1]
            ok = (cx >= 0) & (cy >= 0) & (cx < g.shape[1]) & (cy < g.shape[0])
            self._push(t, cx[ok], cy[ok], ground, 0.)

    def observe(self, t, pose, ground, radius_all=None):
        if radius_all is None and t - self.last < self.period:
            return
        self.last = t
        g = self.grid
        r = self.r1 + 1
        xs = np.arange(-r, r + g.cell, g.cell)
        X, Y = np.meshgrid(pose[0] + xs, pose[1] + xs)
        rel = pc.to_vehicle(pose, np.stack([X, Y], -1))
        d = np.hypot(rel[..., 0], rel[..., 1])
        vis = (rel[..., 0] > 0) & (d >= self.r0) & (d <= self.r1) & (np.abs(np.arctan2(rel[..., 1], rel[..., 0])) <= self.half)
        if radius_all is not None:
            vis = d <= radius_all
        cx, cy, ok = g.index(X[vis], Y[vis])
        self._push(t, cx[ok], cy[ok], ground, 0. if radius_all is not None else self.latency)

    def _push(self, t, cx, cy, ground, latency):
        g = self.grid
        cls = self.truth[cy, cx]
        keep = cls != pc.NEVER
        cx, cy, cls = cx[keep], cy[keep], cls[keep]
        rows = np.zeros(len(cx), dtype=[('kx', '<i4'), ('ky', '<i4'), ('semantic', '<u2'), ('confidence', '<f4'), ('flags', '<u2'),
                                        ('active', 'u1'), ('layer', 'u1'), ('z', '<f4'), ('observed_s', '<f4')])
        rows['kx'], rows['ky'] = cx + g.k0[0], cy + g.k0[1]
        rows['semantic'], rows['confidence'], rows['active'], rows['layer'] = cls, .95, 1, 1
        rows['z'] = ground + np.vectorize(CLASS_Z.get)(cls).astype(np.float32)
        rows['observed_s'] = t
        heapq.heappush(self.queue, (t + latency, id(rows), rows))

    def deliver(self, t, core, ground):
        n = 0
        while self.queue and self.queue[0][0] <= t:
            _, _, rows = heapq.heappop(self.queue)
            core.apply_delta(rows, t, ground)
            n += 1
        return n


# ------------------------------------------------------------------ render
PALETTE = np.zeros((256, 3), np.uint8)
for k, v in pc.CLASS_RGB.items():
    PALETTE[k] = v[::-1]


def render(core, truth, plant, plan, cmd, t, trail, info, scale, crop):
    y0, y1, x0, x1 = crop
    g = core.grid
    iy, ix = np.mgrid[y0:y1, x0:x1]
    known = g.effective(iy, ix)
    img = PALETTE[known].copy()
    unseen = known == pc.NEVER
    img[unseen] = (PALETTE[truth[y0:y1, x0:x1]][unseen] * .35).astype(np.uint8)
    img = cv2.resize(img[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    H = img.shape[0]

    def px(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.column_stack([(xy[:, 0] / g.cell - g.k0[0] - x0) * scale, H - (xy[:, 1] / g.cell - g.k0[1] - y0) * scale]).astype(np.int32)
    if len(trail) > 1:
        cv2.polylines(img, [px(np.asarray(trail))], False, (255, 255, 255), 1, cv2.LINE_AA)
    for sg in (plan.get('path') or []):
        col = (90, 220, 255) if sg['gear'] > 0 else (255, 120, 255)
        cv2.polylines(img, [px(sg['xy'])], False, col, 2, cv2.LINE_AA)
    pose = tuple(plant.pose)
    for name, poly in core.geom.polygons.items():
        if name == 'cutting_line':
            continue
        cv2.polylines(img, [px(pc.to_world(pose, poly))], True, (40, 40, 40) if 'track' in name else (255, 255, 255), 2, cv2.LINE_AA)
    cv2.polylines(img, [px(pc.to_world(pose, core.geom.cut_line))], False, (0, 215, 255), 3, cv2.LINE_AA)
    rep = core.field.report if core.field else dict(phase=core.planner.state, reason=core.planner.reason)
    lines = ['t %6.1f s  阶段 %s' % (t, rep.get('phase', core.planner.state)),
             str(rep.get('reason', core.planner.reason))[:64],
             '局部 %s：%s' % (pc.STATE_LABELS.get(core.planner.state, core.planner.state), core.planner.reason[:56]),
             'v %+.2f m/s  w %+.2f rad/s  L %+.2f R %+.2f  lease %s' % (cmd['v'], cmd['w'], cmd['v_left'], cmd['v_right'], cmd.get('lease', '')),
             '已收 %.0f / %.0f m²  碾压 %.0f m²  行程 %.0f m  （录包世界命令驱动闭环，虚拟车辆，不下发）' % (
                 info['harvested_m2'], info['mission_rice_m2'], info['crushed_m2'], plant.distance)]
    bar = Image.new('RGB', (img.shape[1], 22 * len(lines) + 10), (24, 24, 24))
    draw = ImageDraw.Draw(bar)
    for i, s in enumerate(lines):
        draw.text((8, 4 + 22 * i), s, font=_font(), fill=(235, 235, 235))
    return np.vstack([img, np.asarray(bar)[:, :, ::-1]])


_FONT = []


def _font():
    if not _FONT:
        from sim_render import FONT
        _FONT.append(ImageFont.truetype(FONT, 15))
    return _FONT[0]


def main():
    from pkg_harvester_walk_runtime.simulation import KinematicPlant
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--saved-run', default=None, help='results/full_* of the shadow simulation (deltas + trajectory); '
                    'needed to build the recorded world and for --start-time, not for a --world without --start-time')
    ap.add_argument('--duration', type=float, default=4500.)
    ap.add_argument('--video-every', type=float, default=1.0, help='sim seconds per video frame (0 = no video)')
    ap.add_argument('--world', default=None, help='reuse a world.npz/world.json directory')
    ap.add_argument('--mission', choices=['whole_field', 'perimeter'], default='whole_field',
                    help='whole_field: mission tree; perimeter: local edge/corner/opening behaviour only')
    ap.add_argument('--start-time', type=float, default=None,
                    help='start at the recorded vehicle pose at this recording time (s), e.g. where it began harvesting')
    a = ap.parse_args()
    if a.saved_run is None and (a.world is None or a.start_time is not None):
        ap.error('--saved-run is required unless --world is given without --start-time')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(CFG)
    if a.world:
        z = np.load(Path(a.world) / 'world.npz')
        truth, info = z['truth'], read(Path(a.world) / 'world.json')
        if a.start_time is None:
            from pkg_harvester_walk_runtime.core import assets
            _, vg = assets()
        else:
            vg = read(cfg['base_config'])['navigation']['vehicle_geometry']
    else:
        truth, info, _, vg = build_world(Path(a.saved_run), cfg, out)
    truth, info['assumed_interior_crop_m2'], info['filled_gaps_m2'] = fill_unobserved(truth, info['cell'])
    truth, info['noise_specks_removed'], info['noise_specks_m2'] = drop_noise_specks(truth, info['cell'])
    info['mission_rice_m2'] = float((truth == pc.RICE).sum() * info['cell'] ** 2)
    core = WalkingCore(cfg, vg, info['bounds'], mission='whole_field' if a.mission == 'whole_field' else 'first_corner')
    info['mission'] = a.mission
    info['vehicle_geometry_sha256'] = vg.get('input_sha256')
    assert core.grid.shape == truth.shape
    plant = KinematicPlant(core.geom)
    plant.pose[:] = info['start_pose']
    if a.start_time is not None:
        for line in (Path(a.saved_run) / 'ticks.jsonl').open():
            r = json.loads(line)
            if r['t'] >= a.start_time and r.get('act'):
                plant.pose[:] = (r['act']['x'], r['act']['y'], math.radians(r['act']['yaw']))
                break
        info['start_pose'] = plant.pose.tolist()
        info['start_time_in_recording_s'] = a.start_time
    camera = Camera(core.grid, truth, cfg)
    seed_m = cfg.get('closed_loop', {}).get('start_map_radius_m', 12.)
    seen = observed_by(Path(a.saved_run), a.start_time) if a.start_time is not None else None
    camera.seed(0., tuple(plant.pose), 0., seed_m, seen)
    info['start_map_radius_m'] = seed_m
    info['start_map_recorded_cells'] = 0 if seen is None else int(len(seen))
    rice0 = truth == pc.RICE
    info.update(harvested_m2=0., crushed_m2=0.)
    crushed = np.zeros(truth.shape, bool)
    reversed_over_rice = np.zeros(truth.shape, bool)
    reverse_body_rice = np.zeros(truth.shape, bool)
    reverse_header_rice = np.zeros(truth.shape, bool)
    reverse_distance = 0.
    trail, ticks = [], (out / 'ticks.jsonl').open('w')
    ry, rx = np.nonzero(truth != pc.NEVER)
    pad = 40
    crop = (max(0, ry.min() - pad), min(truth.shape[0], ry.max() + pad), max(0, rx.min() - pad), min(truth.shape[1], rx.max() + pad))
    scale = max(1, int(round(1100 / max(crop[1] - crop[0], crop[3] - crop[2]))))
    video = None
    if a.video_every > 0:
        h = (crop[1] - crop[0]) * scale + 22 * 5 + 10
        w = (crop[3] - crop[2]) * scale
        h, w = h + h % 2, w + w % 2                        # yuv420p needs even dimensions
        video = subprocess.Popen([cfg.get('ffmpeg') or read(cfg['base_config'])['ffmpeg'], '-nostdin', '-loglevel', 'error', '-y',
                                  '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (w, h), '-r', '20', '-i', '-',
                                  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', str(out / 'closed_loop.mp4')], stdin=subprocess.PIPE)
    dt, t, last_frame, wall0 = .1, 0., -1e9, time.time()
    events, phase, idle_since = [], None, None
    moved_at, moved_from = 0., tuple(plant.pose[:2])
    plan_ms = []
    while t < a.duration:
        pose = tuple(plant.pose)
        ground = 0.
        camera.observe(t, pose, ground)
        camera.deliver(t, core, ground)
        c0 = time.perf_counter()
        plan = core.plan_step(t, pose, plant.v, True, core.grid.last_delta_s is not None)
        plan_ms.append((time.perf_counter() - c0) * 1e3)
        cmd = core.control_step(t, pose, plant.v, plan, 0., True)
        # plant + world (cutter harvests truth crop, body over standing crop = crushed)
        for _ in range(2):
            plant.advance(cmd['v_left'], cmd['v_right'], dt / 2)
            p = tuple(plant.pose)
            if plant.v > 1e-3:
                cw = pc.to_world(p, core.geom.cut_line)
                cx, cy, ok = core.grid.index(cw[:, 0], cw[:, 1])
                hit = truth[cy[ok], cx[ok]] == pc.RICE
                truth[cy[ok][hit], cx[ok][hit]] = pc.HARVESTED
            elif plant.v < -1e-3:
                reverse_distance += abs(plant.v) * dt/2
                # Independent world truth at crop-cell centres under the real simulated pose.
                q = np.asarray([p])
                reach = max(core.geom.header_front+core.geom.half_width, core.ground_reach)
                n = int(math.ceil(reach/core.grid.cell))+1
                ix0, iy0 = np.floor(np.asarray(p[:2])/core.grid.cell).astype(int)-core.grid.k0
                yy,xx = np.mgrid[max(0,iy0-n):min(truth.shape[0],iy0+n+1),
                                 max(0,ix0-n):min(truth.shape[1],ix0+n+1)]
                standing = truth[yy,xx] == pc.RICE
                ix,iy = xx[standing],yy[standing]
                centres = (np.column_stack((ix,iy))+core.grid.k0+.5)*core.grid.cell
                for rects, layer in ((core.geom.ground_rects,reverse_body_rice), (core.geom.header_rects,reverse_header_rice)):
                    hit = pc.rectangle_cells(centres,q,rects,0.)[0]
                    layer[iy[hit],ix[hit]] = True
                    reversed_over_rice[iy[hit],ix[hit]] = True
            if abs(plant.v) > 1e-3:
                bw = pc.to_world(p, core.geom.body_pts)
                bx, by, okb = core.grid.index(bw[:, 0], bw[:, 1])
                crushed[by[okb][truth[by[okb], bx[okb]] == pc.RICE], bx[okb][truth[by[okb], bx[okb]] == pc.RICE]] = True
        trail.append(tuple(plant.pose[:2]))
        rep = core.field.report if core.field else dict(phase=core.planner.state, reason=core.planner.reason)
        info['harvested_m2'] = float((rice0 & (truth == pc.HARVESTED)).sum() * core.grid.cell ** 2)
        info['crushed_m2'] = float(crushed.sum() * core.grid.cell ** 2)
        if rep.get('phase') != phase:
            phase = rep.get('phase')
            events.append(dict(t=round(t, 1), phase=phase, reason=rep.get('reason')))
            print('%7.1f s %-10s %s' % (t, phase, rep.get('reason')), flush=True)
        if int(t * 10) % 10 == 0:
            ticks.write(json.dumps(dict(t=round(t, 1), x=round(plant.pose[0], 3), y=round(plant.pose[1], 3), yaw=round(plant.pose[2], 4),
                                        v=round(cmd['v'], 3), w=round(cmd['w'], 3), phase=phase, local=core.planner.state,
                                        harvested_m2=round(info['harvested_m2'], 1), plan_ms=round(plan_ms[-1], 1),
                                        reason=core.planner.reason[:160], note=cmd.get('note', ''), gear=cmd.get('gear'),
                                        closed=rep.get('boundary_closed'), closed_fraction=rep.get('closed_fraction'), open_ring=rep.get('main_open_ring'), components=rep.get('components'),
                                        remaining_m2=rep.get('remaining_m2'), unknown_m2=rep.get('unknown_inside_m2'),
                                        mission_reason=rep.get('reason') if core.field else None,
                                        seg=cmd.get('seg'), segs=cmd.get('segs'), herr=round(cmd.get('heading_err_deg') or 0, 1),
                                        rem=None if cmd.get('d_remaining') is None else round(cmd['d_remaining'], 2)),
                                   separators=(',', ':')) + '\n')
        if video and t - last_frame >= a.video_every:
            last_frame = t
            frame = render(core, truth, plant, plan, cmd, t, trail[-6000:], info, scale, crop)
            frame = cv2.copyMakeBorder(frame, 0, h - frame.shape[0], 0, w - frame.shape[1], cv2.BORDER_CONSTANT, value=(24, 24, 24))
            video.stdin.write(frame.tobytes())
        if rep.get('complete') or rep.get('blocked'):
            break
        if math.hypot(plant.pose[0] - moved_from[0], plant.pose[1] - moved_from[1]) > .5:
            moved_at, moved_from = t, tuple(plant.pose[:2])
        elif t - moved_at > 180:
            events.append(dict(t=round(t, 1), phase='END', reason='no motion for 180 s; waiting for the operator: ' +
                               (rep.get('reason') or '')[:160]))
            print('%7.1f s END        no motion for 180 s' % t, flush=True)
            break
        if not core.field:
            idle_since = (idle_since if idle_since is not None else t) if core.planner.state == 'IDLE' else None
            if idle_since is not None and t - idle_since > 120:
                events.append(dict(t=round(t, 1), phase='END', reason='local planner idle for 120 s (no reachable crop edge)'))
                break
        t = round(t + dt, 3)
    ticks.close()
    if video:
        video.stdin.close()
        video.wait()
    q = np.percentile(plan_ms, [50, 95, 99]) if plan_ms else [0, 0, 0]
    info['reverse_over_standing_m2'] = float(reversed_over_rice.sum()*core.grid.cell**2)
    info['reverse_body_over_standing_m2'] = float(reverse_body_rice.sum()*core.grid.cell**2)
    info['reverse_header_over_standing_m2'] = float(reverse_header_rice.sum()*core.grid.cell**2)
    info['reverse_distance_m'] = round(reverse_distance, 3)
    summary = dict(world=info, sim_time_s=round(t, 1), wall_s=round(time.time() - wall0, 1), events=events,
                   final=dict(core.field.report) if core.field else dict(state=core.planner.state, reason=core.planner.reason),
                   local_events=core.planner.events[-400:], distance_m=round(plant.distance, 1),
                   harvested_fraction=round(info['harvested_m2'] / max(1., info['mission_rice_m2']), 4),
                   plan_ms=dict(p50=round(q[0], 1), p95=round(q[1], 1), p99=round(q[2], 1)),
                   algorithm=cfg.get('algorithm_config'), note=__doc__.split('\n')[0])
    write(out / 'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('sim_time_s', 'wall_s', 'distance_m', 'harvested_fraction', 'plan_ms')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
