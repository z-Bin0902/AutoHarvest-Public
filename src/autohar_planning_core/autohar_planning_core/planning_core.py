"""Causal planning and dual-track control shared by the vehicle runtime and every simulation.

Pure numpy. At decision time tau the planner only receives what an online stack
would hold at tau:
  * semantic XY map deltas whose modelled availability time is <= tau,
  * the latest fused pose emitted by tau (C reference, latency-compensated),
  * the executed header sweep / track traversal of the actual vehicle up to tau.
Outputs: behaviour state, world-frame path (gear and cutting flags), virtual
v/omega, left/right track speeds, header intent and a C8 dry-run frame preview.
Nothing is transmitted to any vehicle or bus.

Impassable cells are the edge of the map: every planned footprint (body, header and
the link between them) keeps the measured boundary margin + lateral error away from
them, with zero tolerance (HardBoundary).
"""
import heapq
import math
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from . import native

RICE, ROAD, HARVESTED, BLOCKED, UNKNOWN, CONFLICT, SWEPT, TRAVERSED = 0, 1, 2, 3, 4, 5, 6, 7
NEVER = 255
NATIVE_UNKNOWN, NATIVE_PENDING = 65535, 8      # libmap_native: no label / disagreement pending
OPEN = (ROAD, HARVESTED, SWEPT, TRAVERSED)
NOT_KNOWN = (UNKNOWN, CONFLICT, NEVER)
CLASS_RGB = {RICE: (46, 160, 67), ROAD: (55, 126, 184), HARVESTED: (230, 174, 45), BLOCKED: (220, 60, 70),
             UNKNOWN: (96, 106, 120), CONFLICT: (183, 136, 255), SWEPT: (252, 224, 150),
             TRAVERSED: (252, 224, 150), NEVER: (16, 26, 38)}
CLASS_NAMES = {RICE: '未收获水稻', ROAD: '道路', HARVESTED: '已收获区域', BLOCKED: '不可通行区域',
               UNKNOWN: '未知', CONFLICT: '冲突/待确认', SWEPT: '执行扫掠(推断已割)', NEVER: '未观测'}

def _lut(classes):
    t = np.zeros(256, bool)
    t[list(classes)] = True
    return t


OPEN_LUT = _lut(OPEN)
OPEN_OR_BLOCKED_LUT = _lut(OPEN + (BLOCKED,))
NOT_KNOWN_LUT = _lut(NOT_KNOWN)
OVERRIDABLE_LUT = _lut((RICE, UNKNOWN, CONFLICT, NEVER))

STATES = ['LOCALIZATION_WAIT', 'PERCEPTION_WAIT', 'EDGE_HARVEST', 'ROW_END', 'CORNER', 'OPENING', 'SEEK_CROP',
          'OBSTACLE_STOP', 'IDLE']
STATE_LABELS = {'LOCALIZATION_WAIT': '等待定位', 'PERCEPTION_WAIT': '等待感知/地图', 'EDGE_HARVEST': '沿边收割',
                'ROW_END': '接近地头', 'CORNER': '转角机动', 'OPENING': '平行开辟转弯空间', 'SEEK_CROP': '前往未收区域',
                'OBSTACLE_STOP': '障碍停车', 'IDLE': '无可收目标'}
STATE_RGB = {'LOCALIZATION_WAIT': (150, 160, 175), 'PERCEPTION_WAIT': (120, 134, 152), 'EDGE_HARVEST': (72, 201, 120),
             'ROW_END': (244, 212, 114), 'CORNER': (255, 150, 72), 'OPENING': (232, 120, 190), 'SEEK_CROP': (97, 223, 236),
             'OBSTACLE_STOP': (235, 80, 90), 'IDLE': (100, 110, 125)}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# LiDAR height above the vehicle ground per class (20261008 full run, 4-30 m, n = 14 M cells; evidence
# class_height_stats_20261031.json): rice p2/p50/p98 0.63/1.06/1.67 m, harvested -0.00/0.26/0.79 m,
# road 0.28/0.59/0.92 m, impassable 0.02/0.67/2.22 m (ridges, ditches, machines: never down-weighted).
HEIGHT_CONSISTENCY = {
    'enabled': True,
    'classes': {'rice': dict(good=[.75, 1.75], bad=[.45, 2.3], up=1.1, down=.5),
                'harvested': dict(good=[-.1, .45], bad=[-.4, .8], up=1.1, down=.5),
                'road': dict(good=[.2, .85], bad=[-.2, 1.3], up=1.1, down=.6),
                'blocked': dict(good=[.15, 3.], bad=[-9., 9.], up=1.1, down=1.)}}
_HC_CLASS = {'rice': 0, 'road': 1, 'harvested': 2, 'blocked': 3}


def height_factor(sem, h, cfg=None):
    """Confidence factor from the cell height above the vehicle ground: up inside the class's typical
    range, down (linearly) towards the implausible range; impassable labels are never down-weighted."""
    cfg = cfg or HEIGHT_CONSISTENCY
    f = np.ones(len(sem), np.float32)
    for name, c in cfg['classes'].items():
        m = sem == _HC_CLASS[name]
        if not m.any():
            continue
        hm = h[m]
        g0, g1 = c['good']
        b0, b1 = c['bad']
        lo = np.clip((hm - b0) / max(1e-6, g0 - b0), 0, 1)      # 0 at the bad limit below, 1 inside good
        hi = np.clip((b1 - hm) / max(1e-6, b1 - g1), 0, 1)
        u = np.minimum(lo, hi)
        f[m] = c['down'] + (c['up'] - c['down']) * u
    return f


def to_world(pose, pts):
    pts = np.asarray(pts, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + pts[..., 0] * c - pts[..., 1] * s, pose[1] + pts[..., 0] * s + pts[..., 1] * c], -1)


def to_vehicle(pose, pts):
    pts = np.asarray(pts, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = pts[..., 0] - pose[0], pts[..., 1] - pose[1]
    return np.stack([dx * c + dy * s, -dx * s + dy * c], -1)


class Geometry:
    """Measured dual-track footprint in C (front/left/up, metres)."""
    def __init__(self, vg):
        b = vg['bounds_C_m']
        self.body = b['body']            # xmin,xmax,ymin,ymax
        self.header = b['header']
        self.ground_rects = [self.body]
        for key in ('left_track', 'right_track'):
            track = b.get(key)
            if track is not None and not (self.body[0] <= track[0] <= track[1] <= self.body[1] and
                              self.body[2] <= track[2] <= track[3] <= self.body[3]):
                self.ground_rects.append(track)
        self.header_rects = [self.header]
        if self.header[0] > self.body[1]:
            self.header_rects.append((self.body[1], self.header[0], self.body[2], self.body[3]))
        self.cutter_x = float(vg['positions_C_m']['cutter'][0])
        self.half_width = float(vg['effective_cutting_width_m']) / 2
        self.cutter_y = float(vg['positions_C_m']['cutter'][1])      # cutting bar may sit off the C centreline
        self.right_end = self.cutter_y - self.half_width
        self.left_end = self.cutter_y + self.half_width
        self.header_front = float(self.header[1])
        self.gauge = float(vg['planning']['geometric_track_gauge_m'])
        self.min_radius = float(min(vg['planning']['minimum_left_radius_m'], vg['planning']['minimum_right_radius_m']))
        self.polygons = {k: np.asarray(v, float)[:, :2] for k, v in vg['polygons_C_m'].items()}

        def lattice(bounds, nx, ny):
            xs = np.linspace(bounds[0] + .1, bounds[1] - .1, nx)
            ys = np.linspace(bounds[2] + .1, bounds[3] - .1, ny)
            return np.stack(np.meshgrid(xs, ys, indexing='ij'), -1).reshape(-1, 2)
        self.body_pts = lattice(self.body, 8, 5)
        self.header_pts = lattice(self.header, 4, 7)
        self.body_fine = lattice(self.body, 18, 10)
        n = int(round(2 * self.half_width / .1)) + 1
        self.cut_line = np.column_stack([np.full(n, self.cutter_x), np.linspace(self.right_end, self.left_end, n)])
        # ground a forward run marks as driven once executed (record_motion records at least these cells): the
        # tracks/body on a half-cell lattice and the cutter line
        self.sweep_pts = np.vstack([lattice((x0 - .1, x1 + .1, y0 - .1, y1 + .1), int(math.ceil((x1 - x0) / .125)) + 1,
                                            int(math.ceil((y1 - y0) / .125)) + 1) for x0, x1, y0, y1 in self.ground_rects]
                                   + [self.cut_line])
        pl = vg['planning']
        self.boundary_margin = float(pl.get('boundary_margin_m') or 0.)
        self.lateral_error = float(pl.get('lateral_error_target_m') or 0.)
        # keep-out test points: outlines (<= 0.2 m apart) of body, body-header link and header plus a 0.5 m interior lattice
        pts = []
        for x0, x1, y0, y1 in (self.body, self.header, (self.body[1], self.header[0], self.body[2], self.body[3])):
            if x1 <= x0:
                continue
            xs = np.linspace(x0, x1, int(math.ceil((x1 - x0) / .2)) + 1)
            ys = np.linspace(y0, y1, int(math.ceil((y1 - y0) / .2)) + 1)
            pts += [np.column_stack([xs, np.full(len(xs), y)]) for y in (y0, y1)]
            pts += [np.column_stack([np.full(len(ys), x), ys]) for x in (x0, x1)]
            pts.append(lattice((x0, x1, y0, y1), max(2, int(math.ceil((x1 - x0) / .5))),
                               max(2, int(math.ceil((y1 - y0) / .5)))))
        self.keepout_pts = np.unique(np.round(np.concatenate(pts), 3), axis=0)

    def edge_offset(self, side, overlap):
        """Lateral C offset from the crop boundary that puts the following cutter end `overlap` past it."""
        return side * (self.half_width - overlap) - self.cutter_y


class PlanningGrid:
    """0.25 m planning raster fed only by map deltas plus executed vehicle history."""
    # Layers the C++ class lookup (native.py) applies on top of raw_effective/reg_valid below: none here, the executed
    # passage for HarvestGrid. A subclass that changes the lookup in another way sets None (Python only).
    native_layers = ()

    def __init__(self, bounds, cell=.25):
        self.cell = cell
        self.k0 = np.floor(np.asarray(bounds[:2]) / cell).astype(int)
        k1 = np.ceil(np.asarray(bounds[2:]) / cell).astype(int)
        self.shape = (int(k1[1] - self.k0[1] + 1), int(k1[0] - self.k0[0] + 1))
        self.cls = np.full(self.shape, NEVER, np.uint8)
        self.conf = np.zeros(self.shape, np.float32)
        self.t_obs = np.full(self.shape, -1e9, np.float32)
        self.t_sweep = np.full(self.shape, -1e9, np.float32)
        self.t_trav = np.full(self.shape, -1e9, np.float32)
        self.rgb = np.zeros(self.shape + (3,), np.uint8)
        self.rgb[:] = CLASS_RGB[NEVER]
        # regularized layer (map_regularize.py): valid only while no newer observation/execution touched the cell
        self.use_reg = False
        self.reg = np.full(self.shape, NEVER, np.uint8)
        self.reg_reason = np.zeros(self.shape, np.uint8)
        self.t_reg = np.full(self.shape, -2e9, np.float32)   # below the -1e9 'never' of t_obs/t_sweep/t_trav: invalid until committed
        # label kept after LiDAR free-space carving deactivated the cell (not re-observed since)
        self.stale = np.zeros(self.shape, bool)
        # observation history per cell for the impassable-occupancy regularization: + confidence per low
        # impassable report, - confidence per rice/road/harvested report (clipped); tall = latest report is a
        # tall impassable object (machine), which history must never erase
        self.ev = np.zeros(self.shape, np.float32)
        self.ev_max = 12.
        self.tall = np.zeros(self.shape, bool)
        # LiDAR height consistency: confidence factor of the latest report (diagnostic) and its configuration
        self.height_cfg = None
        self.hcf = np.ones(self.shape, np.float32)
        self.keepout = np.zeros(self.shape, bool)     # display only: clearance band of the latest HardBoundary
        self.blk = np.zeros(self.shape, bool)         # effective class == BLOCKED (kept current by _recolor)
        self.unk = np.zeros(self.shape, bool)         # effective class unknown/conflict (observed but no label)
        self.version = 0                              # bumped by every delta / regularization commit
        self.ground_is_road = False                   # vehicle stands on a (raised) road: heights are not field-relative
        self.cleared_kept = 0
        self.cleared_dropped = 0
        self.updates = 0
        self.last_delta_s = None
        self.outside = 0
        self.palette = np.zeros((256, 3), np.uint8)
        for k, v in CLASS_RGB.items():
            self.palette[k] = v

    def index(self, x, y):
        ix = np.floor(np.asarray(x) / self.cell).astype(np.int64) - self.k0[0]
        iy = np.floor(np.asarray(y) / self.cell).astype(np.int64) - self.k0[1]
        ok = (ix >= 0) & (iy >= 0) & (ix < self.shape[1]) & (iy < self.shape[0])
        return ix, iy, ok

    def raw_effective(self, iy, ix):
        c = self.cls[iy, ix].copy()
        obs = self.t_obs[iy, ix]
        over = OVERRIDABLE_LUT[c]
        c[over & (self.t_sweep[iy, ix] > obs)] = SWEPT
        c[over & (c != SWEPT) & (self.t_trav[iy, ix] > obs)] = TRAVERSED
        return c

    def reg_valid(self, iy, ix):
        t = self.t_reg[iy, ix]
        return (t >= self.t_obs[iy, ix]) & (t >= self.t_sweep[iy, ix]) & (t >= self.t_trav[iy, ix])

    def _native_harvested(self):
        return self.harvested if self.native_layers else None

    def effective(self, iy, ix):
        if native.lib is not None and self.native_layers is not None:
            c = native.effective(self, iy, ix, self._native_harvested())
            if c is not None:
                return c
        c = self.raw_effective(iy, ix)
        if self.use_reg:
            v = self.reg_valid(iy, ix)
            c[v] = self.reg[iy, ix][v]
        return c

    def classes_at(self, x, y):
        if native.lib is not None and self.native_layers is not None:
            out = native.classes_at(self, x, y, self._native_harvested())
            if out is not None:
                return out
        ix, iy, ok = self.index(x, y)
        out = np.full(np.shape(x), NEVER, np.uint8)
        out[ok] = self.effective(iy[ok], ix[ok])
        return out

    def confirmed_reverse_ground(self, iy, ix, requirement='open'):
        native = self.cls[iy, ix]
        current = self.effective(iy, ix)
        if requirement == 'observed':
            # Header overhang on a measured retrace still needs observed terrain.
            known = (native == RICE) | (native == ROAD) | (native == HARVESTED)
            return known & ((current == RICE) | OPEN_LUT[current])
        swept = self.t_sweep[iy, ix]
        cut_since_observation = (native == RICE) & (swept > -1e8) & (swept > self.t_obs[iy, ix])
        opened = (native == HARVESTED) | cut_since_observation
        if requirement == 'open':
            opened |= native == ROAD
        elif requirement in ('measured_edge', 'driven'):
            passed = self.t_trav[iy, ix]
            opened |= (native == RICE) & (passed > -1e8) & (passed > self.t_obs[iy, ix])
            if requirement == 'driven':
                # Ground the vehicle actually cut or drove over since it was last observed, or road.
                opened |= native == ROAD
        return opened & OPEN_LUT[current]

    def _recolor(self, iy, ix):
        eff = self.effective(iy, ix)
        self.blk[iy, ix] = eff == BLOCKED
        self.unk[iy, ix] = (eff == UNKNOWN) | (eff == CONFLICT)
        rgb = self.palette[eff]
        if self.use_reg:
            inferred = (self.reg_reason[iy, ix] != 0) & self.reg_valid(iy, ix)
            rgb[inferred] = (rgb[inferred].astype(np.uint16) * 11 // 20 + 58).astype(np.uint8)   # desaturated = inferred
        self.rgb[iy, ix] = rgb

    def refresh(self):
        """Recompute the derived layers after cls/conf/t_* were written directly (tests, offline tools)."""
        iy, ix = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        self._recolor(iy, ix)
        self.version += 1

    def apply_delta(self, rows, avail_s, ground_z=None, tall_m=1.4):
        """Native planar rows -> classes.

        * A valid native label stays valid while a disagreement is only pending (the native map
          itself keeps the winner until pending_limit_s); only a timed-out disagreement is CONFLICT.
        * LiDAR free-space carving deactivates cells whose stored point a later ray passed
          through. Rays graze the rice canopy and carve it although the ground and its class are
          unchanged, so the last label is kept (stale) until the cell is observed again. A tall
          impassable label (> tall_m above the vehicle's ground) that is carved away was a moving
          object (tractor, trailer) and becomes UNKNOWN.
        """
        a = rows[rows['layer'] == 1]
        ix = a['kx'].astype(np.int64) - self.k0[0]
        iy = a['ky'].astype(np.int64) - self.k0[1]
        ok = (ix >= 0) & (iy >= 0) & (ix < self.shape[1]) & (iy < self.shape[0])
        self.outside += int((~ok).sum())
        a, ix, iy = a[ok], ix[ok], iy[ok]
        sem = a['semantic'].astype(np.int32)
        valid = sem != NATIVE_UNKNOWN
        cls = np.where(valid, sem, np.where((a['flags'] & NATIVE_PENDING) != 0, CONFLICT, UNKNOWN))
        cleared = a['active'] == 0
        if cleared.any():
            prev = self.cls[iy, ix]
            keep_prev = cleared & ~valid & (prev <= BLOCKED)
            cls = np.where(keep_prev, prev, cls)
            moved = cleared & (cls == BLOCKED)
            moved &= (a['z'] - ground_z > tall_m) if ground_z is not None else False
            cls = np.where(moved, UNKNOWN, cls)
            self.cleared_kept += int((cleared & (cls <= BLOCKED)).sum())
            self.cleared_dropped += int((cleared & (cls > BLOCKED)).sum())
        # observation history: observed (active) rows only; tall impassable objects are flagged, not counted
        obs = ~cleared & valid
        w = np.asarray(a['confidence'], np.float32).copy()
        hcfg = self.height_cfg
        if hcfg and hcfg.get('enabled') and ground_z is not None and not self.ground_is_road:
            # semantic label vs LiDAR height above the vehicle ground: raise/lower the report's confidence
            f = height_factor(sem, a['z'] - ground_z, hcfg)
            f[~obs] = 1.
            w = np.clip(w * f, 0., 1.)
            self.hcf[iy[obs], ix[obs]] = f[obs]
        low = (a['z'] - ground_z <= tall_m) if ground_z is not None else np.ones(len(a), bool)
        self.tall[iy[obs], ix[obs]] = (sem[obs] == BLOCKED) & ~low[obs]
        pos = obs & (sem == BLOCKED) & low
        neg = obs & ((sem == RICE) | (sem == ROAD) | (sem == HARVESTED))
        if pos.any() or neg.any():
            np.add.at(self.ev, (iy[pos], ix[pos]), w[pos])
            np.add.at(self.ev, (iy[neg], ix[neg]), -w[neg])
            m = pos | neg
            self.ev[iy[m], ix[m]] = np.clip(self.ev[iy[m], ix[m]], -self.ev_max, self.ev_max)
        self.stale[iy, ix] = cleared & (cls <= BLOCKED)
        self.cls[iy, ix] = cls.astype(np.uint8)
        self.conf[iy, ix] = w
        self.t_obs[iy, ix] = a['observed_s']
        self._recolor(iy, ix)
        self.updates += 1
        self.version += 1
        self.last_delta_s = avail_s
        return len(a)

    def mark(self, pts_world, t, layer):
        ix, iy, ok = self.index(pts_world[..., 0].ravel(), pts_world[..., 1].ravel())
        ix, iy = ix[ok], iy[ok]
        if not len(ix):
            return 0
        getattr(self, layer)[iy, ix] = t
        self._recolor(iy, ix)
        return len(ix)


# ---------------------------------------------------------------- impassable = map boundary (hard)
def place(poses, local):
    """World coordinates of vehicle-frame points for each (x, y, yaw) pose: arrays (n_poses, n_points)."""
    poses = np.asarray(poses, float).reshape(-1, 3)
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    return (poses[:, None, 0] + local[None, :, 0] * c - local[None, :, 1] * s,
            poses[:, None, 1] + local[None, :, 0] * s + local[None, :, 1] * c)


class HardBoundary:
    """Keep-out built from the effective (raw + regularized) impassable cells around the vehicle.

    forbidden = impassable cells plus every cell whose centre lies within clearance + cell/2 of an
    impassable cell centre; clearance = measured boundary margin + lateral error target.
    Anything outside the window counts as forbidden, so a plan can never leave the checked area.
    A footprint that already lies in the keep-out (the recorded vehicle drove there) may only move
    away: for the first `relax_m` of a path the band is waived and the number of footprint test
    points inside impassable cells may not exceed `floor` (the present number plus a small
    tolerance; zero if none is inside now). A tracked vehicle cannot pivot, so the rear corner
    swings outwards while turning away; the overlap area, not the deepest point, is what must not
    grow. After `relax_m` the full clearance applies.
    """
    def __init__(self, grid, x, y, half_m, clearance):
        c = grid.cell
        self.grid, self.clearance, self.cx, self.cy = grid, float(clearance), float(x), float(y)
        self.ix0 = max(0, int(math.floor((x - half_m) / c)) - grid.k0[0])
        self.iy0 = max(0, int(math.floor((y - half_m) / c)) - grid.k0[1])
        ix1 = min(grid.shape[1], int(math.ceil((x + half_m) / c)) - grid.k0[0])
        iy1 = min(grid.shape[0], int(math.ceil((y + half_m) / c)) - grid.k0[1])
        self.shape = (max(0, iy1 - self.iy0), max(0, ix1 - self.ix0))
        win = (slice(self.iy0, self.iy0 + self.shape[0]), slice(self.ix0, self.ix0 + self.shape[1]))
        self.blocked = grid.blk[win]
        r = (self.clearance + c / 2) / c
        R = int(math.floor(r + 1e-9))
        dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
        self.forbidden = ndi.binary_dilation(self.blocked, dx * dx + dy * dy <= r * r + 1e-9) if self.blocked.any() \
            else np.zeros(self.shape, bool)
        # signed edge distance to impassable cells near the vehicle (exact within 16 m, capped at +-10 m):
        # escape checks, display and statistics
        self.sd = np.full(self.shape, np.inf, np.float32)
        k, m = int(26 / c), int(10 / c)
        vy, vx = int(math.floor(y / c)) - grid.k0[1] - self.iy0, int(math.floor(x / c)) - grid.k0[0] - self.ix0
        sy = slice(max(0, vy - k), max(0, min(self.shape[0], vy + k)))
        sx = slice(max(0, vx - k), max(0, min(self.shape[1], vx + k)))
        sub = self.blocked[sy, sx]
        if sub.size:
            if sub.any():
                d = np.where(sub, c / 2 - ndi.distance_transform_edt(sub) * c,
                             ndi.distance_transform_edt(~sub) * c - c / 2).astype(np.float32)
            else:
                d = np.full(sub.shape, np.inf, np.float32)
            inner = np.zeros(sub.shape, bool)
            inner[max(0, vy - k - sy.start + m):vy - sy.start + k - m, max(0, vx - k - sx.start + m):vx - sx.start + k - m] = True
            self.sd[sy, sx] = np.where(inner, np.clip(d, -10., 10.), np.inf)
        self.version = grid.version
        q = int(30 / c)
        oy, ox = slice(max(0, vy - q), max(0, vy + q)), slice(max(0, vx - q), max(0, vx + q))
        win_c = grid.cls[win][oy, ox]
        rr = np.hypot(*np.ogrid[oy.start - vy:oy.start - vy + win_c.shape[0], ox.start - vx:ox.start - vx + win_c.shape[1]]) * c <= 30.
        observed = ((win_c != NEVER) | (grid.t_sweep[win][oy, ox] > -1e8) | (grid.t_trav[win][oy, ox] > -1e8)) & rr
        n = int(observed.sum())
        self.unknown_near = float((grid.unk[win][oy, ox] & observed).sum() / n) if n else None
        self._components = None
        prev = getattr(grid, '_keepout_slice', None)
        if prev is not None:
            grid.keepout[prev] = False
        grid.keepout[win] = self.forbidden & ~self.blocked
        grid._keepout_slice = win

    def _local(self, X, Y):
        ix, iy, ok = self.grid.index(X, Y)
        lx, ly = ix - self.ix0, iy - self.iy0
        inside = ok & (lx >= 0) & (ly >= 0) & (lx < self.shape[1]) & (ly < self.shape[0])
        return np.where(inside, lx, 0), np.where(inside, ly, 0), inside

    def flat(self, X, Y):
        lx, ly, inside = self._local(X, Y)
        return np.where(inside, ly * self.shape[1] + lx, -1)

    def masks(self, X, Y):
        """(forbidden, impassable, signed distance) at world points; outside the window = forbidden."""
        lx, ly, inside = self._local(X, Y)
        return (np.where(inside, self.forbidden[ly, lx], True), np.where(inside, self.blocked[ly, lx], True),
                np.where(inside, self.sd[ly, lx], -np.inf))

    def clearance_at(self, poses, local):
        """Signed minimum clearance (m, cell-edge approximation, within +-10; negative = footprint inside
        impassable cells) from the footprints to impassable cells."""
        if native.lib is not None:
            return native.clearance(self, poses, local)
        X, Y = place(poses, local)
        _, _, d = self.masks(X, Y)
        return float(np.clip(d.min(), -10., 10.)) if d.size else 10.

    def overlap(self, poses, local):
        """Footprint test points inside impassable cells, per pose."""
        X, Y = place(poses, local)
        return self.masks(X, Y)[1].sum(1)

    def hits(self, poses, local, floor=None, s=None, relax_m=0.):
        """Per-pose bool: footprint enters the keep-out; while s <= relax_m (escape) only more than
        `floor` test points inside impassable cells count."""
        if native.lib is not None:
            return native.hits(self, poses, local, floor, s, relax_m)
        X, Y = place(poses, local)
        f, b, _ = self.masks(X, Y)
        h = f.any(1)
        if relax_m > 0 and s is not None and floor is not None:
            early = np.asarray(s) <= relax_m
            h[early] = b[early].sum(1) > floor
        return h

    def first_hit(self, poses, local, floor=None, s=None, relax_m=0.):
        h = self.hits(poses, local, floor, s, relax_m)
        k = np.flatnonzero(h)
        return int(k[0]) if len(k) else None

    def connected(self, X, Y, seeds):
        """True where world points lie in a free component (4-connected, outside the keep-out) that
        contains one of the seed points: the field region the vehicle is in."""
        if self._components is None:
            self._components = ndi.label(~self.forbidden)[0]
        lab = self._components
        sf = self.flat(*seeds)
        ids = np.unique(lab.ravel()[sf[sf >= 0]])
        ids = ids[ids > 0]
        fl = self.flat(X, Y)
        out = np.zeros(np.shape(X), bool)
        m = fl >= 0
        out[m] = np.isin(lab.ravel()[fl[m]], ids)
        return out


# ---------------------------------------------------------------- perception of crop edges
EDGE_XS = np.arange(1.0, 26.01, .5)
EDGE_YS = np.arange(-8.0, 8.001, .25)


def sample_frame(grid, pose, xs, ys):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    X = pose[0] + xs[:, None] * c - ys[None, :] * s
    Y = pose[1] + xs[:, None] * s + ys[None, :] * c
    return grid.classes_at(X, Y)


def window_mean(mask, w):
    cs = np.concatenate([np.zeros((mask.shape[0], 1)), np.cumsum(mask, 1)], 1)
    return (cs[:, w:] - cs[:, :-w]) / w


def ransac_line(x, y, tol=.3, min_inliers=6):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n < min_inliers:
        return None
    ii, jj = np.triu_indices(n, 1)
    keep = np.abs(x[jj] - x[ii]) >= 1.0
    ii, jj = ii[keep], jj[keep]
    if not len(ii):
        return None
    if len(ii) > 400:
        pick = np.linspace(0, len(ii) - 1, 400).astype(int)
        ii, jj = ii[pick], jj[pick]
    b = (y[jj] - y[ii]) / (x[jj] - x[ii])
    a = y[ii] - b * x[ii]
    res = np.abs(y[None, :] - (a[:, None] + b[:, None] * x[None, :]))
    inl_all = res <= tol
    cnt = inl_all.sum(1)
    err = np.where(inl_all, res, 0).sum(1)
    k = int(np.lexsort((err, -cnt))[0])
    if cnt[k] < min_inliers:
        return None
    inl = inl_all[k]
    A = np.column_stack([np.ones(inl.sum()), x[inl]])
    (a, b), *_ = np.linalg.lstsq(A, y[inl], rcond=None)
    resid = float(np.sqrt(np.mean((y[inl] - (a + b * x[inl])) ** 2)))
    return dict(a=float(a), b=float(b), inliers=inl, resid=resid, x_lo=float(x[inl].min()), x_hi=float(x[inl].max()))


def line_in_frame(prior, pose):
    """World line (two points) to y = a + b x in the vehicle frame of pose."""
    p = to_vehicle(pose, np.asarray(prior, float))
    if abs(p[1, 0] - p[0, 0]) < 1e-6:
        return None
    b = (p[1, 1] - p[0, 1]) / (p[1, 0] - p[0, 0])
    return p[0, 1] - b * p[0, 0], b


def detect_edge(grid, pose, cfg, geom, prior=None, survey=False):
    """Rice / opened-ground boundary near the header edge.

    side=+1: rice on the left of the boundary (right header end follows it).
    side=-1: rice on the right of the boundary.
    """
    C = sample_frame(grid, pose, EDGE_XS, EDGE_YS)
    opened, _ = _edge_from_surface(C, pose, cfg, geom, prior, OPEN_LUT[C])
    outside = (C == BLOCKED) | (C == ROAD)
    if survey and outside.any():
        # Roads and banks both define the physical outer edge. Keep following it
        # across an executed harvested strip; later headland laps still follow
        # standing crop. Actual rice, not promoted passage, supplies row ends.
        interior = np.isin(C, (RICE, HARVESTED, SWEPT))
        bank, _ = _edge_from_surface(C, pose, cfg, geom, None, outside, interior)
        open_span = opened['x_hi']-opened['x_lo'] if opened else 0.
        # Direct road/rice contact and a parallel harvested strip have equal
        # spans. In the outer pass, prefer the observed physical edge on a tie.
        if bank and bank['x_hi']-bank['x_lo'] >= max(6., open_span):
            bank['outer_bank'] = True
            return bank, C
    return opened, C


def _edge_from_surface(C, pose, cfg, geom, prior, surface, interior=None):
    rice = C == RICE
    w = 4
    R = window_mean(rice if interior is None else interior, w)
    O = window_mean(surface, w)
    js = np.arange(w, len(EDGE_YS) - w + 1)
    yb = EDGE_YS[js] - .125
    patterns = {+1: (R[:, js] >= .75) & (O[:, js - w] >= .75), -1: (O[:, js] >= .75) & (R[:, js - w] >= .75)}
    pref = cfg['mission']['crop_side']
    order = [pref, -pref] if cfg['mission'].get('allow_opposite_side') else [pref]
    if prior and prior.get('side') in order:
        order = [prior['side']] + [s for s in order if s != prior['side']]
    found = []
    for side in order:
        ok = patterns[side]
        line = None
        if prior and prior.get('side') == side:
            line = line_in_frame(prior['world'], pose)
        if line is not None:
            expect = line[0] + line[1] * EDGE_XS
            gate = cfg['planning']['edge_gate_tracked_m']
        else:
            expect = np.full(len(EDGE_XS), -geom.edge_offset(side, cfg['planning']['overlap_m']))
            gate = cfg['planning']['edge_gate_initial_m']
        xs, ys = [], []
        for i in range(len(EDGE_XS)):
            cand = np.flatnonzero(ok[i])
            if not len(cand):
                continue
            d = np.abs(yb[cand] - expect[i])
            k = int(np.argmin(d))
            if d[k] <= gate:
                xs.append(EDGE_XS[i])
                ys.append(yb[cand[k]])
        fit = ransac_line(xs, ys, min_inliers=cfg['planning']['edge_min_rows'])
        if not fit:
            continue
        if abs(fit['b']) > math.tan(math.radians(cfg['planning']['edge_max_slope_deg'])):
            continue
        if fit['x_hi'] - fit['x_lo'] < cfg['planning']['edge_min_span_m']:
            continue
        at_cutter = fit['a'] + fit['b'] * geom.cutter_x
        expect_cutter = float(np.interp(geom.cutter_x, EDGE_XS, expect))
        if abs(at_cutter - expect_cutter) > gate + .5:
            continue
        fit.update(side=side, n=int(fit['inliers'].sum()), points=np.column_stack([np.asarray(xs)[fit['inliers']],
                                                                                    np.asarray(ys)[fit['inliers']]]))
        found.append(fit)
        break
    if not found:
        return None, C
    e = found[0]
    e.pop('inliers')
    side, a, b = e['side'], e['a'], e['b']
    # Strip that the next pass would cut: from the boundary into the crop.
    width = 2 * geom.half_width - cfg['planning']['overlap_m']
    rows = []
    for i, x in enumerate(EDGE_XS):
        y0 = a + b * x
        lo, hi = (y0, y0 + width) if side > 0 else (y0 - width, y0)
        sel = (EDGE_YS >= lo) & (EDGE_YS <= hi)
        c = C[i, sel]
        n = max(1, len(c))
        rows.append((float((c == RICE).sum() / n), float(OPEN_OR_BLOCKED_LUT[c].sum() / n),
                     float(NOT_KNOWN_LUT[c].sum() / n), float((c == BLOCKED).sum() / n),
                     float(np.isin(c, (HARVESTED, SWEPT)).sum() / n)))
    rows = np.asarray(rows)
    x_end = None
    x_vis = float(EDGE_XS[-1])
    x_block = None
    seen_rice = False
    notch = int(round(cfg['planning'].get('row_end_notch_m', 2.) / (EDGE_XS[1] - EDGE_XS[0])))
    for i in range(len(EDGE_XS)):
        x = EDGE_XS[i]
        if x < 2.0:
            continue
        if rows[i, 0] >= .4:
            seen_rice = True
        if x_block is None and rows[i, 3] >= .3:
            x_block = float(x)
        if i + 1 < len(EDGE_XS):
            if rows[i, 1] >= .6 and rows[i + 1, 1] >= .6 and seen_rice:
                # a short harvested notch in the next strip (crop resumes within row_end_notch_m) is not a row end;
                # road, impassable or unseen ground there still ends the row
                ahead = rows[i:i + notch + 1]
                resume = np.flatnonzero(ahead[:, 0] >= .4)
                if not (len(resume) and (ahead[:resume[0], 4] >= .5).all()):
                    x_end = float(x - .25)
                    break
            # the near field is occluded by the header; only a gap farther out limits speed
            if x >= 6.0 and rows[i, 2] >= .6 and rows[i + 1, 2] >= .6:
                x_vis = float(x)
                break
    near = (EDGE_XS >= geom.cutter_x - .25) & (EDGE_XS <= geom.cutter_x + 2.0)
    e.update(x_end=x_end, x_vis=x_vis, x_block=x_block, cutting_now=bool(rows[near, 0].mean() >= .4),
             strip_rice=rows[:, 0].tolist())
    e['world'] = to_world(pose, np.array([[0., a], [10., a + 10 * b]])).tolist()
    e['end_world'] = None if x_end is None else to_world(pose, np.array([[x_end, a + b * x_end]]))[0].tolist()
    e['heading'] = wrap(pose[2] + math.atan(b))
    e['overlap_actual'] = float((a + b * geom.cutter_x - geom.right_end) if side > 0
                                else (geom.left_end - (a + b * geom.cutter_x)))
    e['points_world'] = to_world(pose, e.pop('points')).tolist()
    return e, C


def detect_front(grid, pose, edge, geom, cfg):
    """Forward boundary of the crop block beyond the row end (the next edge)."""
    side, a, b = edge['side'], edge['a'], edge['b']
    t = np.array([1., b]) / math.hypot(1, b)
    n = side * np.array([-t[1], t[0]])
    o = np.array([0., a])
    s_end = edge['x_end'] if edge['x_end'] is not None else geom.cutter_x
    bank = edge.get('outer_bank', False)
    # A keep-out stop can be triggered well before the physical end of the crop. Search the
    # observed forward range for the far bank, rather than treating that stop as the field corner.
    ss = np.arange(s_end - 16, max(s_end + 8., EDGE_XS[-1] if bank else 0.) + .01, .25)
    us = np.arange(.25, 14.01, .25)
    P = o + ss[:, None, None] * t + us[None, :, None] * n
    W = to_world(pose, P)
    C = grid.classes_at(W[..., 0], W[..., 1])
    pu, ps, bank_support = [], [], []
    for j in range(len(us)):
        col = C[:, j]
        r = np.flatnonzero(col == RICE)
        if len(r) < 4:
            continue
        # the block being cut ends at its first gap of a metre or more: rice farther on, past harvested ground (the
        # strip the outer pass left at the bank, seen from a headland lap), is another piece. Taken as the next edge
        # it put the corner exit beside the bank, a swath off the crop, where no edge was found (fields A, B 11-09)
        gap = np.flatnonzero(np.diff(r) > 4)
        k = r[gap[0]] if len(gap) else r.max()
        after = col[k + 1:k + 5]
        beyond = ((after == BLOCKED) | (after == ROAD)) if bank else OPEN_OR_BLOCKED_LUT[after]
        if len(after) >= 3 and beyond.mean() >= .6:
            # At an outer road edge the next road also needs an inset corner
            # target. Ordinary inner-lap crop/harvested transitions stay unchanged.
            bank_support.append(((after == BLOCKED) | (bank & (after == ROAD))).mean() >= .6)
            pu.append(us[j])
            ps.append(ss[k] + .125)
    fit = ransac_line(pu, ps, tol=.4, min_inliers=6)
    assumed = False
    if not fit or abs(fit['b']) > math.tan(math.radians(40)) or fit['x_hi']-fit['x_lo'] < 1.25:
        fit = dict(a=float(s_end), b=0., resid=None, x_lo=None, x_hi=None)
        assumed = True
    c, d = fit['a'], fit['b']
    h = d * t + n
    h /= np.linalg.norm(h)
    m = side * np.array([-h[1], h[0]])
    f0 = o + c * t
    return dict(f0=f0, h=h, m=m, scale=math.hypot(1, d), assumed=assumed, columns=len(pu),
                hard_end=bool(not assumed and any(bank_support)),
                world=to_world(pose, np.array([f0, f0 + 10 * h])).tolist())


# ---------------------------------------------------------------- Reeds-Shepp (unit radius)
def _mod2pi(x):
    v = math.fmod(x, 2 * math.pi)
    if v < -math.pi:
        v += 2 * math.pi
    elif v > math.pi:
        v -= 2 * math.pi
    return v


def _polar(x, y):
    return math.hypot(x, y), math.atan2(y, x)


def _LSL(x, y, phi):
    u, t = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if 0 <= t <= math.pi:
        v = _mod2pi(phi - t)
        if 0 <= v <= math.pi:
            return [t, u, v], 'LSL'


def _LSR(x, y, phi):
    u1, t1 = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    u1 = u1 * u1
    if u1 >= 4:
        u = math.sqrt(u1 - 4)
        t = _mod2pi(t1 + math.atan2(2, u))
        v = _mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, u, v], 'LSR'


def _LxRxL(x, y, phi):
    u1, th = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4:
        A = math.acos(.25 * u1)
        t = _mod2pi(A + th + math.pi / 2)
        u = _mod2pi(math.pi - 2 * A)
        v = _mod2pi(phi - t - u)
        return [t, -u, v], 'LRL'


def _LxRL(x, y, phi):
    u1, th = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4:
        A = math.acos(.25 * u1)
        t = _mod2pi(A + th + math.pi / 2)
        u = _mod2pi(math.pi - 2 * A)
        v = _mod2pi(-phi + t + u)
        return [t, -u, -v], 'LRL'


def _LRxL(x, y, phi):
    u1, th = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4:
        u = math.acos(1 - u1 * u1 * .125)
        A = math.asin(max(-1, min(1, 2 * math.sin(u) / u1))) if u1 > 1e-9 else 0
        t = _mod2pi(-A + th + math.pi / 2)
        v = _mod2pi(t - u - phi)
        return [t, u, -v], 'LRL'


def _LRxLR(x, y, phi):
    u1, th = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 <= 2:
        A = math.acos((u1 + 2) * .25)
        t = _mod2pi(th + A + math.pi / 2)
        u = _mod2pi(A)
        v = _mod2pi(phi - t + 2 * u)
        if t >= 0 and u >= 0 and v >= 0:
            return [t, u, -u, -v], 'LRLR'


def _LxRLxR(x, y, phi):
    u1, th = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    u2 = (20 - u1 * u1) / 16
    if 0 <= u2 <= 1 and u1 > 1e-9:
        u = math.acos(u2)
        A = math.asin(max(-1, min(1, 2 * math.sin(u) / u1)))
        t = _mod2pi(th + A + math.pi / 2)
        v = _mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -u, -u, v], 'LRLR'


def _LxR90SL(x, y, phi):
    u1, th = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2:
        r = math.sqrt(u1 * u1 - 4)
        u = r - 2
        A = math.atan2(2, r)
        t = _mod2pi(th + A + math.pi / 2)
        v = _mod2pi(t - phi + math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -v], 'LRSL'


def _LSR90xL(x, y, phi):
    u1, th = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2:
        r = math.sqrt(u1 * u1 - 4)
        u = r - 2
        A = math.atan2(r, 2)
        t = _mod2pi(th - A + math.pi / 2)
        v = _mod2pi(t - phi - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u, math.pi / 2, -v], 'LSRL'


def _LxR90SR(x, y, phi):
    u1, th = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2:
        t = _mod2pi(th + math.pi / 2)
        u = u1 - 2
        v = _mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -v], 'LRSR'


def _LSL90xR(x, y, phi):
    u1, th = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2:
        t = _mod2pi(th)
        u = u1 - 2
        v = _mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u, math.pi / 2, -v], 'LSLR'


def _LxR90SL90xR(x, y, phi):
    u1, th = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 4:
        r = math.sqrt(u1 * u1 - 4)
        u = r - 4
        A = math.atan2(2, r)
        t = _mod2pi(th + A + math.pi / 2)
        v = _mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -math.pi / 2, v], 'LRSLR'


_RS_FUNCS = [_LSL, _LSR, _LxRxL, _LxRL, _LRxL, _LRxLR, _LxRLxR, _LxR90SL, _LxR90SR, _LSR90xL, _LSL90xR, _LxR90SL90xR]


def _integrate(segs, start, radius):
    x, y, th = start
    for steer, l in segs:
        d = l * radius
        if steer == 'S':
            x += d * math.cos(th)
            y += d * math.sin(th)
        elif steer == 'L':
            nth = th + l
            x += radius * (math.sin(nth) - math.sin(th))
            y += radius * (-math.cos(nth) + math.cos(th))
            th = nth
        else:
            nth = th - l
            x += radius * (-math.sin(nth) + math.sin(th))
            y += radius * (math.cos(nth) - math.cos(th))
            th = nth
    return x, y, th


def reeds_shepp(start, goal, radius):
    """All Reeds-Shepp words start->goal; each candidate is verified by integration."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    c, s = math.cos(start[2]), math.sin(start[2])
    x = (c * dx + s * dy) / radius
    y = (-s * dx + c * dy) / radius
    phi = _mod2pi(goal[2] - start[2])
    flip = {'L': 'R', 'R': 'L', 'S': 'S'}
    out = []
    for f in _RS_FUNCS:
        for tf, rf in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            r = f(tf * x, rf * y, tf * rf * phi)
            if not r:
                continue
            lengths, word = r
            steer = list(word if len(word) == len(lengths) else word)
            if len(steer) != len(lengths):
                steer = (list(word) + ['S'] * 5)[:len(lengths)]
            if rf < 0:
                steer = [flip[k] for k in steer]
            segs = [(k, tf * l) for k, l in zip(steer, lengths) if abs(l) > 1e-6]
            if not segs:
                continue
            ex, ey, eth = _integrate(segs, start, radius)
            if math.hypot(ex - goal[0], ey - goal[1]) > .05 or abs(wrap(eth - goal[2])) > math.radians(1):
                continue
            out.append(segs)
    uniq, seen = [], set()
    for segs in sorted(out, key=lambda q: sum(abs(l) for _, l in q)):
        key = tuple((k, round(l, 3)) for k, l in segs)
        if key not in seen:
            seen.add(key)
            uniq.append(segs)
    return uniq


def sample_segments(segs, start, radius, step=.1):
    """Dense poses with gear (+1/-1); returns list of runs with a constant gear."""
    if native.lib is not None:
        counts = [max(1, int(math.ceil(abs(l) * radius / step))) for _, l in segs]
        pts = native.sample_segments(segs, counts, start, radius)
        gears = np.array([int(np.sign(segs[0][1]))] + [g for (_, l), n in zip(segs, counts) for g in [1 if l > 0 else -1]*n])
    else:
        x, y, th = start
        pts, gears = [(x, y, th)], [int(np.sign(segs[0][1]))]
        for steer, l in segs:
            d = abs(l) * radius
            n = max(1, int(math.ceil(d / step)))
            g = 1 if l > 0 else -1
            for _ in range(n):
                dl = (l / n)
                x, y, th = _integrate([(steer, dl)], (x, y, th), radius)
                pts.append((x, y, th))
                gears.append(g)
        pts = np.asarray(pts)
        gears = np.asarray(gears)
    gears[0] = gears[1]
    runs = []
    start_i = 0
    for i in range(1, len(gears) + 1):
        if i == len(gears) or gears[i] != gears[start_i]:
            lo = max(0, start_i - 1)
            runs.append(dict(xy=pts[lo:i, :2], yaw=pts[lo:i, 2], gear=int(gears[start_i])))
            start_i = i
    return runs


# ---------------------------------------------------------------- path evaluation
def segment(xy, yaw, gear, cut, vmax, kind):
    xy = np.asarray(xy, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    return dict(xy=xy, yaw=np.asarray(yaw, float), gear=int(gear), cut=bool(cut), vmax=float(vmax), s=d, kind=kind)


def speed_profile(path, C):
    """Time parameterization of a planned path, written into every segment:
      v_profile  speed limit per sample: segment vmax, lateral acceleration on the path curvature
                 (v <= sqrt(a_lat / |kappa|)), deceleration into every gear change / final stop and
                 acceleration out of a standstill (gear change), both on the configured limits;
      t_profile  cumulative time at that speed (the planned timing of the path).
    Idempotent; the controller follows v_profile and keeps its own tracking-error slowdown on top."""
    if not path or 'v_profile' in path[0]:
        return path
    a_lat = float(C.get('lateral_accel_max', .35))
    acc, dec = float(C['accel']), float(C['decel'])
    vmin = float(C.get('profile_min_speed', .05))
    creep = float(C.get('profile_start_speed', .2))
    t0 = 0.
    for i, sg in enumerate(path):
        s = np.asarray(sg['s'], float)
        n = len(s)
        v = np.full(n, float(sg['vmax']))
        if n >= 3:
            yaw = np.unwrap(np.asarray(sg['yaw'], float))
            ds = np.maximum(np.gradient(s), 1e-3)
            kappa = np.abs(np.gradient(yaw) / ds)
            win = max(1, int(round(.6 / max(1e-3, float(np.median(np.diff(s)))))))     # +-0.6 m: curvature ahead/behind
            kappa = ndi.maximum_filter1d(kappa, 2 * win + 1, mode='nearest')
            v = np.minimum(v, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
        last = i == len(path) - 1
        stop_end = (last and sg.get('stop_at_end', False)) or (not last and path[i + 1]['gear'] != sg['gear'])
        start_still = i > 0 and path[i - 1]['gear'] != sg['gear']
        d = np.diff(s)
        if stop_end:
            v[-1] = 0.
        for j in range(n - 2, -1, -1):
            v[j] = min(v[j], math.sqrt(v[j + 1] ** 2 + 2 * dec * d[j]))
        if start_still:
            # pull away from the standstill at a creep speed: an exact 0 at the first sample would hold a vehicle
            # that stands on it forever (the controller's own acceleration limit shapes the real ramp)
            v[0] = min(v[0], creep)
            for j in range(1, n):
                v[j] = min(v[j], math.sqrt(v[j - 1] ** 2 + 2 * acc * d[j - 1]))
        mid = np.maximum(.5 * (v[1:] + v[:-1]), vmin)
        sg['v_profile'] = v
        sg['t_profile'] = t0 + np.r_[0., np.cumsum(d / mid)]
        t0 = float(sg['t_profile'][-1])
    return path


def boundary_clearance(cfg, geom):
    c = cfg['planning'].get('boundary', {}).get('clearance_m')
    return float(c) if c is not None else geom.boundary_margin + geom.lateral_error


def path_poses(segs, step=.2):
    """Dense (x, y, yaw) poses and their arc length along a list of segments."""
    poses, s, base = [], [], 0.
    for sg in segs:
        k = np.unique(np.r_[np.searchsorted(sg['s'], np.arange(0., sg['s'][-1], step)), len(sg['s']) - 1])
        poses.append(np.column_stack([sg['xy'][k], sg['yaw'][k]]))
        s.append(base + sg['s'][k])
        base += float(sg['s'][-1])
    return np.concatenate(poses), np.concatenate(s)


def rectangle_cells(cells, poses, rects, half, along=0., across=0.):
    """Intersection between vehicle rectangles and raster cells, on both sets of axes."""
    c, sn = np.cos(poses[:,2,None]), np.sin(poses[:,2,None])
    dx, dy = cells[:,0]-poses[:,0,None], cells[:,1]-poses[:,1,None]
    u, v = dx*c+dy*sn, -dx*sn+dy*c
    extra = half*(np.abs(c)+np.abs(sn))
    hit = np.zeros(u.shape, bool)
    for x0,x1,y0,y1 in rects:
        cx, cy = (x0+x1)/2, (y0+y1)/2
        hx, hy = (x1-x0)/2+along, (y1-y0)/2+across
        hit |= ((np.abs(u-cx)<hx+extra) & (np.abs(v-cy)<hy+extra) &
                (np.abs(dx-c*cx+sn*cy)<np.abs(c)*hx+np.abs(sn)*hy+half) &
                (np.abs(dy-sn*cx-c*cy)<np.abs(sn)*hx+np.abs(c)*hy+half))
    return hit


def sweep_intersects(cells, starts, ends, rects, half, radius):
    mids = (starts+ends)/2
    delta = (ends-starts)/2
    c, sn = np.cos(mids[:,2]), np.sin(mids[:,2])
    rotation = radius*np.abs(delta[:,2])
    along = np.abs(delta[:,0]*c+delta[:,1]*sn)+rotation
    across = np.abs(-delta[:,0]*sn+delta[:,1]*c)+rotation
    possible = rectangle_cells(cells,mids,rects,half,along[:,None],across[:,None])
    for i in np.flatnonzero(possible.any(axis=1)):
        nearby = cells[possible[i]]
        a, m, b = starts[i], mids[i], ends[i]
        if rectangle_cells(nearby,np.array([a,m,b]),rects,half).any():
            return True
        # Tighten only ambiguous tangent contacts. At sub-millimetre resolution the remaining
        # envelope is still treated as occupied, never waived as an allowed area of standing crop.
        if max(along[i],across[i]) <= .0005:
            return True
        if sweep_intersects(nearby,np.array([a,m]),np.array([m,b]),rects,half,radius):
            return True
    return False


def footprint_on_ground(grid, rects, xy, yaw, requirement, centres_only=False, extra=None):
    """extra: flat cells (iy*nx+ix) that count as open in addition, the ground earlier forward runs of the same plan
    drive over (forward_sweep)."""
    poses = np.column_stack((xy, np.unwrap(yaw)))
    radius = max(np.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))) for x0,x1,y0,y1 in rects)
    lo = np.floor((poses[:, :2].min(axis=0)-radius)/grid.cell).astype(int)-grid.k0-1
    hi = np.floor((poses[:, :2].max(axis=0)+radius)/grid.cell).astype(int)-grid.k0+1
    yy, xx = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    valid = (xx>=0) & (yy>=0) & (xx<grid.shape[1]) & (yy<grid.shape[0])
    opened = np.zeros(valid.shape, bool)
    opened[valid] = grid.confirmed_reverse_ground(yy[valid], xx[valid], requirement)
    if extra is not None and len(extra) and not opened.all():
        opened[valid] |= np.isin(yy[valid]*grid.shape[1]+xx[valid], extra)
    if opened.all():
        return True
    cells = (np.column_stack((xx[~opened], yy[~opened]))+grid.k0+.5)*grid.cell
    travel = np.r_[0., np.cumsum(np.hypot(*np.diff(poses[:,:2], axis=0).T)
                                 +radius*np.abs(np.diff(poses[:,2])))]
    stations = np.unique(np.r_[travel, np.arange(0., travel[-1], min(.10,grid.cell/2))])
    samples = np.column_stack([np.interp(stations, travel, col) for col in poses.T])
    # Enclose each motion between adjacent poses. Straight reversing adds longitudinal reach
    # only; it does not sweep an extra strip to the left or right of the measured track.
    starts = samples[:-1] if len(samples)>1 else samples
    ends = samples[1:] if len(samples)>1 else samples
    if native.lib is not None:
        return not native.sweep_blocked(cells, starts, ends, rects, 0. if centres_only else grid.cell/2, radius,
                                        grid.cell)
    for i in range(0, len(starts), 32):
        q = starts[i:i+32]
        nearby = cells[((cells>=q[:,:2].min(axis=0)-radius-grid.cell) &
                        (cells<=q[:,:2].max(axis=0)+radius+grid.cell)).all(axis=1)]
        if len(nearby) and sweep_intersects(nearby,q,ends[i:i+32],rects,0. if centres_only else grid.cell/2,radius):
            return False
    return True


def clipped_halfplane(points, distances):
    """Keep the half of a convex polygon with signed distance <= 0."""
    out = []
    for i, point in enumerate(points):
        d, old_d = distances[i], distances[i-1]
        if (d>0) != (old_d>0):
            old = points[i-1]
            out.append(old + old_d/(old_d-d)*(point-old))
        if d<=0:
            out.append(point)
    return np.asarray(out).reshape(-1,2)


def clip_to_cell(polygon, centre, half):
    points = polygon - centre
    for axis, sign in ((0,1), (0,-1), (1,1), (1,-1)):
        points = clipped_halfplane(points,sign*points[:,axis]-half)
    return points+centre


def has_area(points):
    if len(points)<3:
        return False
    relative = points-points[0]
    twice_area = relative[:,0] @ np.roll(relative[:,1],-1) - relative[:,1] @ np.roll(relative[:,0],-1)
    return abs(twice_area)>1e-16


def covered_contact(contact, recorded, rect):
    """Subtract real measured rectangles, keeping gaps between their footprints."""
    x0,x1,y0,y1 = np.asarray(rect)+np.array([-1.,1.,-1.,1.])*1e-9
    c,s = np.cos(recorded[:,2,None]), np.sin(recorded[:,2,None])
    dx,dy = contact[:,0]-recorded[:,0,None],contact[:,1]-recorded[:,1,None]
    along, across = dx*c+dy*s,-dx*s+dy*c
    if ((along>=x0)&(along<=x1)&(across>=y0)&(across<=y1)).all(axis=1).any():
        return True
    hit = (along.max(1)>=x0)&(along.min(1)<=x1)&(across.max(1)>=y0)&(across.min(1)<=y1)
    remaining = [contact]
    for pose in recorded[hit]:
        uncovered = []
        for part in remaining:
            local = to_vehicle(pose,part)
            if (local[:,0].max()<x0 or local[:,0].min()>x1
                    or local[:,1].max()<y0 or local[:,1].min()>y1):
                uncovered.append(part)
                continue
            for axis,sign,limit in ((0,-1,-x0),(0,1,x1),(1,-1,-y0),(1,1,y1)):
                d = sign*local[:,axis]-limit
                outside = clipped_halfplane(local,-d)
                if has_area(outside):
                    uncovered.append(to_world(pose,outside))
                local = clipped_halfplane(local,d)
                if not has_area(local):
                    break
        remaining = uncovered
        if not remaining:
            return True
    return False


def turn_envelope(a, b, corners, radius):
    # A turning vertex deviates from its chord by at most the sagitta.
    origin = (a[:2]+b[:2])/2
    vertices = np.vstack((to_world(a,corners),to_world(b,corners)))-origin
    sagitta = 2*radius*math.sin(wrap(a[2]-b[2])/4)**2
    pad = sagitta*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    vertices = (vertices[:,None,:]+pad).reshape(-1,2)
    return vertices[ConvexHull(vertices).vertices]+origin


def measured_pose(a, b, fraction):
    """Constant-turn interpolation of consecutive measured poses (stable near straight).

    The positional arc joins both measurements; yaw uses the same wrapped turn.
    No width or lateral allowance is added to the executed corridor.
    """
    a, b = np.asarray(a), np.asarray(b)
    u = np.asarray(fraction)
    angle = wrap(b[...,2]-a[...,2])
    chord = b[...,:2]-a[...,:2]
    turn = (u-1)*angle/2
    scale = u*np.sinc(u*angle/(2*np.pi))/np.sinc(angle/(2*np.pi))
    c, sn = np.cos(turn), np.sin(turn)
    delta = np.stack((c*chord[...,0]-sn*chord[...,1], sn*chord[...,0]+c*chord[...,1]),axis=-1)
    return np.concatenate((a[...,:2]+scale[...,None]*delta,
                           (a[...,2]+u*angle)[...,None]),axis=-1)


def measured_projection(pose, reference):
    """Nearest point on the continuous measured return, plus interval and fraction."""
    k = int(np.argmin(np.linalg.norm(reference[:,:2]-pose[:2],axis=1)))
    lo, hi = max(0,k-1), min(len(reference),k+2)
    a, b = reference[lo:hi-1], reference[lo+1:hi]
    chord = b[:,:2]-a[:,:2]
    length = np.linalg.norm(chord,axis=1)
    angle = wrap(b[:,2]-a[:,2])
    u = np.clip(np.sum((pose[:2]-a[:,:2])*chord,axis=1)/np.maximum(length**2,1e-15),0.,1.)
    # Newton projection onto the short arc, avoiding a distant centre for tiny turns.
    arc = length/np.sinc(angle/(2*np.pi))
    chord_heading = np.arctan2(chord[:,1],chord[:,0])
    for _ in range(3):
        q = measured_pose(a,b,u)
        h = chord_heading+(u-.5)*angle
        tangent = np.column_stack((np.cos(h),np.sin(h)))
        u = np.clip(u+np.sum((pose[:2]-q[:,:2])*tangent,axis=1)/np.maximum(arc,1e-12),0.,1.)
    q = measured_pose(a,b,u)
    j = int(np.argmin(np.linalg.norm(q[:,:2]-pose[:2],axis=1)))
    return q[j], lo+j, float(u[j])


def fits_measured_return(grid, geom, xy, yaw, reference):
    """The nominal portion must retrace this blade pass exactly. Any actual pose
    offset may touch a marginal rice cell only inside its previously occupied part."""
    poses = np.column_stack((xy,yaw))
    if reference is None or len(poses)<2 or len(reference)<2:
        return False
    end = int(np.argmin(np.linalg.norm(reference[:,:2]-poses[-1,:2],axis=1)))+1
    first = end-len(poses)
    if first>=0 and np.array_equal(poses,reference[first:end]):
        return True
    join = first+1
    if join<0 or not np.array_equal(poses[1:],reference[join:end]):
        return False
    projected, _, _ = measured_projection(poses[0], reference)
    offset = poses[0,:2]-projected[:2]
    rotation = wrap(poses[0,2]-projected[2])
    if np.linalg.norm(offset)+geom.header_front*abs(rotation)>max(geom.lateral_error,.02):
        return False
    # Floating point reconstruction only (10 nanometres), not a tracking allowance.
    if np.linalg.norm(offset)+geom.header_front*abs(rotation)<1e-8:
        return True

    # Enclose all body poses between the current pose and its projection onto the
    # measured return. Work only on unconfirmed cells that this small envelope touches.
    mid = np.r_[(poses[0,:2]+projected[:2])/2, projected[2]+rotation/2]
    half = grid.cell/2
    for x0,x1,y0,y1 in geom.ground_rects:
        radius = np.hypot(max(abs(x0),abs(x1)),max(abs(y0),abs(y1)))
        corners = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        box = turn_envelope(poses[0],projected,corners,radius)
        lo = np.floor(box.min(0)/grid.cell).astype(int)-grid.k0
        hi = np.floor(box.max(0)/grid.cell).astype(int)-grid.k0
        if (lo<0).any() or hi[0]>=grid.shape[1] or hi[1]>=grid.shape[0]:
            return False
        iy,ix = np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        unknown_cut = ~grid.confirmed_reverse_ground(iy,ix,'harvested')
        cells = (np.column_stack((ix[unknown_cut],iy[unknown_cut]))+grid.k0+.5)*grid.cell
        recorded = np.vstack((reference[np.linalg.norm(reference[:,:2]-mid[:2],axis=1)<=2*radius+grid.cell],
                              projected))
        for cell in cells:
            contact = clip_to_cell(box,cell,half)
            if has_area(contact) and not covered_contact(contact,recorded,(x0,x1,y0,y1)):
                return False
    return True


def reverse_rules(cfg):
    """Reverse-ground options of the planning configuration, shared by the planner, the mission and the runtime guard."""
    P = cfg['planning']
    return dict(crop_edge_allowance_m=P.get('crop_edge_allowance_m', 0.),
                driven_ground=bool(P.get('reverse_on_driven_ground', False)))


def reverse_is_open(grid, geom, xy, yaw, measured_retrace=False, reference=None, crop_edge_allowance_m=0.,
                    driven_ground=False, extra=None):
    # Only the crop rule gets an edge band. Always check the real, full footprint
    # against obstacles/unknown ground; never paint this permitted crop as harvested.
    # driven_ground (operator rule, 2026-11-08): any reverse may use ground the vehicle actually cut or drove
    # over; the outer band of the body and the header may overhang observed standing crop.
    # extra: cells earlier forward runs of the same plan drive over (forward_sweep); open once those runs are done.
    margin = float(crop_edge_allowance_m)
    if not 0. <= margin <= .2:
        raise ValueError('crop_edge_allowance_m must be between 0 and 0.20 m')
    core = 'driven' if driven_ground else 'harvested'
    edge_clear = False
    if margin > 0.:
        inner = [(x0+margin,x1-margin,y0+margin,y1-margin) for x0,x1,y0,y1 in geom.ground_rects]
        if any(x0>=x1 or y0>=y1 for x0,x1,y0,y1 in inner):
            return False
        edge_clear = (footprint_on_ground(grid,geom.ground_rects,xy,yaw,'observed',extra=extra)
                      and footprint_on_ground(grid,inner,xy,yaw,core,extra=extra))
    elif driven_ground:
        edge_clear = footprint_on_ground(grid,geom.ground_rects,xy,yaw,'driven',extra=extra)
    if not edge_clear and not footprint_on_ground(grid,geom.ground_rects,xy,yaw,'harvested',extra=extra):
        if (not measured_retrace or reference is None
                or not footprint_on_ground(grid,geom.ground_rects,xy,yaw,'measured_edge')
                or not footprint_on_ground(grid,geom.ground_rects,xy,yaw,'harvested',centres_only=True)
                or not fits_measured_return(grid,geom,xy,yaw,reference)):
            return False
    header_ground = 'observed' if measured_retrace or driven_ground else 'open'
    return footprint_on_ground(grid,geom.header_rects,xy,yaw,header_ground,extra=extra)


def forward_sweep(grid, geom, xy, yaw, step=.25):
    """Flat cells (iy*nx+ix) under the tracks/body and the cutter line along a forward run: the ground the run marks as
    driven once executed. A reverse run later in the same plan may use it (evaluate_path, corner_search)."""
    xy = np.asarray(xy, float)
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    k = np.unique(np.r_[np.searchsorted(s, np.arange(0., s[-1], step)), len(s)-1])
    X, Y = place(np.column_stack((xy[k], np.asarray(yaw, float)[k])), geom.sweep_pts)
    ix, iy, ok = grid.index(X.ravel(), Y.ravel())
    return np.unique(iy[ok]*grid.shape[1]+ix[ok])


def reverse_guard(grid, geom, pose, plan, distance, crop_edge_allowance_m=0., driven_ground=False, deviation_m=None):
    """Run-time check of a reverse run. deviation_m (operator rule 2026-11-09, planning.reverse_deviation_m): an
    ordinary reverse may run up to deviation_m off its plan (offset plus heading error at the header front); the
    planned run itself is checked again on the current map and the actual footprint must stay off impassable cells.
    The allowance only adds runs: a run whose footprint at the actual pose passes goes on as before. Without it only
    the footprint at the actual pose is checked, which stopped connections planned close to the cut edge at a few
    centimetres of tracking error (field A cleanup blocked, 2026-11-09)."""
    path = plan.get('path') or []
    index = (plan.get('maneuver') or {}).get('seg', 0)
    if plan.get('stop') or not 0 <= index < len(path) or path[index]['gear'] >= 0:
        return True
    sg = path[index]
    k = int(np.argmin(np.linalg.norm(sg['xy']-pose[:2], axis=1)))
    measured = sg['kind'] == 'OUTER_RETRACE'
    end = min(len(sg['s']), np.searchsorted(sg['s'], sg['s'][k]+distance)+1)
    def open_from_pose():
        return reverse_is_open(grid, geom, np.vstack((pose[:2], sg['xy'][k:end])),
                               np.r_[pose[2], sg['yaw'][k:end]], measured, sg.get('measured_return'),
                               crop_edge_allowance_m, driven_ground)
    if deviation_m is not None and not measured:
        if open_from_pose():
            return True    # field A corner, 2026-11-10: 1.8 cm sideways and 3.5 deg off the plan counted 0.207 m, stopped
        # sideways off the plan only, against the interpolated nearest pose on the run (its heading follows the turn):
        # a vehicle that rolled past the start of a reverse just reverses a little further (field A's first corner:
        # 0.17 m past the start, 0.208 m to the nearest planned point, stopped for good); a single sample's heading
        # on a reverse along the recorded track is too noisy at the header front
        q, _, _ = measured_projection(np.asarray(pose, float), np.column_stack((sg['xy'], sg['yaw'])))
        h = float(q[2])
        d = np.asarray(pose[:2], float)-q[:2]
        if abs(-math.sin(h)*d[0]+math.cos(h)*d[1]) + geom.header_front*abs(wrap(h-pose[2])) > deviation_m:
            return False
        def on_impassable(p):
            X, Y = place(np.asarray(p, float)[None], geom.keepout_pts)
            return int((grid.classes_at(X, Y) == BLOCKED).sum())
        if on_impassable(pose) > on_impassable(q):
            return False                                     # the deviation pushes the footprint onto impassable cells
        lo = max(0, min(k, len(sg['xy'])-2))
        hi = max(lo+2, end)
        return reverse_is_open(grid, geom, sg['xy'][lo:hi], sg['yaw'][lo:hi], False, None, crop_edge_allowance_m,
                               driven_ground)
    if measured:
        reference = sg.get('measured_return')
        if reference is not None and len(reference)>=2:
            projected, _, _ = measured_projection(np.asarray(pose), reference)
            if (np.linalg.norm(projected[:2]-pose[:2]) + geom.header_front*abs(wrap(projected[2]-pose[2]))
                    > max(geom.lateral_error,.02)):
                return False
        else:
            # Ordinary/header-only return still has to stay on the planned corridor.
            projected, _, _ = measured_projection(np.asarray(pose), np.column_stack((sg['xy'],sg['yaw'])))
            if (np.linalg.norm(projected[:2]-pose[:2]) + geom.header_front*abs(wrap(projected[2]-pose[2]))
                    > max(geom.lateral_error,.02)):
                return False
    return open_from_pose()


def evaluate_path(grid, geom, segs, cfg, hard=None, floor=None, relax_m=0., plan_sweep=False):
    """Ordered footprint evaluation: header cutting before body passage is respected.

    Hard rule: no footprint along the path may enter the impassable keep-out (HardBoundary).
    plan_sweep: a reverse run may also use the ground earlier forward runs of this path cut and drive over. Only for the
    searched corner turn (short steps, checked again at run time): a general connection planned that way left about
    7 cm for tracking error, and the run-time reverse guard stopped it at every cusp (field B coverage, 2026-11-08)."""
    W = cfg['planning']['weights']
    if hard is None:
        B = cfg['planning'].get('boundary', {})
        x0, y0 = segs[0]['xy'][0]
        hard = HardBoundary(grid, x0, y0, B.get('window_half_m', 60.), boundary_clearance(cfg, geom))
    dense, s_dense = path_poses(segs)
    hit = hard.first_hit(dense, geom.keepout_pts, floor, s_dense, relax_m)
    clear_m = hard.clearance_at(dense[::2], geom.keepout_pts)
    poses, gears, cuts = [], [], []
    for sg in segs:
        k = np.unique(np.r_[np.arange(0, len(sg['xy']), 4), len(sg['xy']) - 1])
        poses.append(np.column_stack([sg['xy'][k], sg['yaw'][k]]))
        gears += [sg['gear']] * len(k)
        cuts += [sg['cut']] * len(k)
    P = np.concatenate(poses)
    gears = np.asarray(gears)
    cuts = np.asarray(cuts)
    idx = np.arange(len(P))

    def place(local):
        c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
        X = P[:, None, 0] + local[None, :, 0] * c[:, None] - local[None, :, 1] * s[:, None]
        Y = P[:, None, 1] + local[None, :, 0] * s[:, None] + local[None, :, 1] * c[:, None]
        ix, iy, ok = grid.index(X, Y)
        flat = np.where(ok, iy * grid.shape[1] + ix, -1)
        cls = np.full(X.shape, NEVER, np.uint8)
        cls[ok] = grid.effective(iy[ok], ix[ok])
        return flat, cls
    bf, bc = place(geom.body_pts)
    hf, hc = place(geom.header_pts)
    area = grid.cell ** 2
    blocked = int((bc == BLOCKED).sum() + (hc == BLOCKED).sum())
    # first index at which the lowered, forward-moving header cuts each rice cell
    cutting = (gears > 0) & cuts
    hcut = hf[cutting][hc[cutting] == RICE]
    hidx = np.broadcast_to(idx[:, None], hf.shape)[cutting][hc[cutting] == RICE]
    if len(hcut):
        order = np.lexsort((hidx, hcut))
        u, first = np.unique(hcut[order], return_index=True)
        first_idx = hidx[order][first]
    else:
        u, first_idx = np.empty(0, np.int64), np.empty(0, np.int64)
    rb = bc == RICE
    bflat = bf[rb]
    bidx = np.broadcast_to(idx[:, None], bf.shape)[rb]
    pos = np.searchsorted(u, bflat)
    pos = np.clip(pos, 0, max(0, len(u) - 1))
    already = (len(u) > 0) & (u[pos] == bflat) & (first_idx[pos] < bidx) if len(u) else np.zeros(len(bflat), bool)
    crushed = np.unique(bflat[~already])
    unknown_body = np.unique(bf[NOT_KNOWN_LUT[bc]])
    body_cells = np.unique(bf[bf >= 0])
    header_raised_rice = np.unique(hf[~cutting[:, None].repeat(hf.shape[1], 1) & (hc == RICE)])
    harvest = len(u)
    length = sum(float(sg['s'][-1]) for sg in segs)
    rev = sum(float(sg['s'][-1]) for sg in segs if sg['gear'] < 0)
    changes = sum(1 for a, b in zip(segs[:-1], segs[1:]) if a['gear'] != b['gear'])
    unknown_frac = len(unknown_body) / max(1, len(body_cells))
    rules, swept, reverse_clear = reverse_rules(cfg), np.empty(0, np.int64), True
    for i, sg in enumerate(segs):
        if sg['gear'] < 0:
            if not reverse_is_open(grid, geom, sg['xy'], sg['yaw'], sg['kind'] == 'OUTER_RETRACE', sg.get('measured_return'),
                                   extra=swept, **rules):
                reverse_clear = False
                break
        elif plan_sweep and any(later['gear'] < 0 for later in segs[i + 1:]):
            # a reverse run after this forward run may use the ground it cuts and drives over
            swept = np.union1d(swept, forward_sweep(grid, geom, sg['xy'], sg['yaw']))
    feasible = hit is None and reverse_clear and unknown_frac <= cfg['planning']['unknown_body_reject']
    cost = (W['length'] * length + W['reverse'] * rev + W['gear_change'] * changes + W['crush'] * len(crushed) * area
            + W['unknown'] * len(unknown_body) * area + W['raised_header_rice'] * len(header_raised_rice) * area
            - W['harvest'] * harvest * area)
    result = dict(cost=float(cost) if feasible else float('inf'), feasible=bool(feasible), length=length,
                reverse=rev, reverse_unconfirmed=not reverse_clear, gear_changes=changes, crushed_m2=len(crushed) * area, unknown_m2=len(unknown_body) * area,
                harvest_m2=harvest * area, blocked_hits=blocked, unknown_frac=unknown_frac,
                boundary_hit_s=None if hit is None else round(float(s_dense[hit]), 2), clearance_m=round(clear_m, 3))
    diagnostics = getattr(grid, 'path_diagnostics', None)
    if diagnostics is not None and not feasible:
        diagnostics.append(dict(evaluation=result.copy(),
            boundary_pose=None if hit is None else dense[hit].copy(),
            segments=[dict(kind=sg.get('kind'),gear=sg['gear'],cut=sg['cut'],
                           start=sg['xy'][0].copy(),end=sg['xy'][-1].copy()) for sg in segs]))
    return result


def rs_candidates(grid, geom, cfg, pose, entries, follow_len, label, hard=None, floor=None, relax_m=0.):
    """Reeds-Shepp candidates to each entry pose, plus a straight run-in; best by map cost."""
    P = cfg['planning']
    C = cfg['control']
    cands = []
    for entry in entries:
        for radius in P['turn_radii_m']:
            for segs in reeds_shepp(pose, entry, radius)[:P['rs_per_target']]:
                runs = sample_segments(segs, pose, radius)
                path = []
                for i, r in enumerate(runs):
                    fwd = r['gear'] > 0
                    last = i == len(runs) - 1
                    cutting = label in ('CORNER', 'OPENING')       # header lowered: these runs harvest into crop
                    cut = fwd and (last or cutting)
                    v = (C['v_turn_cut'] if cut else C['v_transit']) if fwd else C['v_reverse']
                    path.append(segment(r['xy'], r['yaw'], r['gear'], cut and cutting, v, label))
                # straight follow-up along the target edge (same gear joints need no stop)
                h = np.array([math.cos(entry[2]), math.sin(entry[2])])
                xy = np.asarray(entry[:2]) + np.arange(0, follow_len + .01, .2)[:, None] * h
                path.append(segment(xy, np.full(len(xy), entry[2]), 1, True, C['v_harvest'], label + '_FOLLOW'))
                cands.append((path, radius, segs))
    cands.sort(key=lambda c: sum(sg['s'][-1] for sg in c[0]))
    scored = []
    for path, radius, segs in cands[:P['rs_evaluate']]:
        ev = evaluate_path(grid, geom, path, cfg, hard, floor, relax_m)
        scored.append((ev['cost'], ev, path, radius, segs))
    scored.sort(key=lambda q: q[0])
    return scored


def _rect_points(rect, step, grow=0.):
    x0, x1, y0, y1 = rect[0]-grow, rect[1]+grow, rect[2]-grow, rect[3]+grow
    xs = np.linspace(x0, x1, max(2, int(math.ceil((x1-x0)/step))+1))
    ys = np.linspace(y0, y1, max(2, int(math.ceil((y1-y0)/step))+1))
    return np.stack(np.meshgrid(xs, ys, indexing='ij'), -1).reshape(-1, 2)


def corner_search(grid, geom, cfg, pose, goal, hard, floor=None, relax_m=0.):
    """corner_search_steps in one call."""
    for result in corner_search_steps(grid, geom, cfg, pose, goal, hard, floor, relax_m):
        if result is not None:
            return result


def corner_search_steps(grid, geom, cfg, pose, goal, hard, floor=None, relax_m=0., slice_s=None):
    """Turn onto the next edge in several forward and reverse moves where no single Reeds–Shepp curve fits (a bank on
    both sides of the corner: the tail swings out at the start of every turn and the header reaches ahead).

    Weighted hybrid A* over steps of the turning radius, gentle arcs and straight steps in both gears. Forward steps
    cut (header lowered). A reverse step follows reverse_is_open: body core on ground cut or driven over, its outer
    crop_edge_allowance_m and the header over observed crop; the ground the forward steps of this plan cut and drive
    over before it counts as well (forward_sweep). Every footprint stays out of the keep-out. The goal is a forward
    pose along the next edge: goal o (world point on it), h (its heading), m (unit normal into the crop), lat (C offset
    range along m), along (range along h). Yields (path, info); path is None when nothing is found within the budget
    (planning.corner_search). With slice_s it yields None after every slice_s seconds of search first, the caller
    resuming it on later ticks: the budget counts search time only, so the result is the one an unsliced call gives
    (the rasters and keep-out are taken when the search starts)."""
    P, C = cfg['planning'], cfg['control']
    W, S = P['weights'], P.get('corner_search', {})
    rules = reverse_rules(cfg)
    margin, driven = rules['crop_edge_allowance_m'], rules['driven_ground']
    R = float(S.get('radius_m') or min(P['turn_radii_m']))
    bins = int(S.get('yaw_bins', 100))
    gentle = float(S.get('gentle_radius_m', 16.))
    L = gentle*2*math.pi/bins                 # a gentle step turns one yaw bin, a step of radius R gentle/R bins
    c, xy_cell = grid.cell, float(S.get('xy_cell_m', .4))
    n = max(2, int(math.ceil(L/.2)))
    prims = []
    for g in (1, -1):
        for k in (0., 1/R, -1/R, 1/gentle, -1/gentle):
            s = np.linspace(0., L, n+1)*g
            th = k*s
            x, y = (np.sin(th)/k, (1-np.cos(th))/k) if k else (s, np.zeros(n+1))
            prims.append((g, k, np.column_stack((x, y, th))[1:], np.abs(s[1:])))
    go, mv = np.asarray(goal['o'], float), np.asarray(goal['m'], float)
    h2 = float(goal['h'])
    hv = np.array([math.cos(h2), math.sin(h2)])
    lat_lo, lat_hi = goal['lat']
    a_lo, a_hi = goal.get('along', (-2., 15.))
    tol = math.radians(S.get('heading_tol_deg', 8.))
    # raster around the corner: reverse ground rules, unknown ground, in-plan sweep bits
    half = float(S.get('window_half_m', 30.))
    mx, my = (pose[0]+go[0])/2, (pose[1]+go[1])/2
    wx0, wy0 = int(math.floor((mx-half)/c))-grid.k0[0], int(math.floor((my-half)/c))-grid.k0[1]
    nx = ny = int(math.ceil(2*half/c))
    yy, xx = np.mgrid[wy0:wy0+ny, wx0:wx0+nx]
    valid = (xx >= 0) & (yy >= 0) & (xx < grid.shape[1]) & (yy < grid.shape[0])

    def raster(requirement):
        a = np.zeros((ny, nx), bool)
        a[valid] = grid.confirmed_reverse_ground(yy[valid], xx[valid], requirement)
        return a.ravel()
    unknown = np.ones((ny, nx), bool)
    unknown[valid] = NOT_KNOWN_LUT[grid.effective(yy[valid], xx[valid])]
    unknown = unknown.ravel()
    core = [(x0+margin, x1-margin, y0+margin, y1-margin) for x0, x1, y0, y1 in geom.ground_rects]
    checks = [(np.vstack([_rect_points(r, c/2, c/2) for r in core]), raster('driven' if driven else 'harvested')),
              (np.vstack([_rect_points(r, c/2, c/2) for r in geom.header_rects]), raster('observed' if driven else 'open'))]
    if margin > 0:
        checks.append((np.vstack([_rect_points(r, c/2, c/2) for r in geom.ground_rects]), raster('observed')))

    def window(X, Y):
        ix = np.floor(X/c).astype(int)-grid.k0[0]-wx0
        iy = np.floor(Y/c).astype(int)-grid.k0[1]-wy0
        return np.where((ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny), iy*nx+ix, -1)

    def heuristic(x, y, th):
        # scalar products (not d @ hv, which may go through BLAS): the C++ search computes the same bits
        dx, dy = x-go[0], y-go[1]
        a, l = dx*hv[0]+dy*hv[1], dx*mv[0]+dy*mv[1]
        return max(math.hypot(max(0., a_lo-a, a-a_hi), max(0., lat_lo-l, l-lat_hi)), R*abs(wrap(th-h2)))

    def key(x, y, th, g):
        return int(math.floor(x/xy_cell)), int(math.floor(y/xy_cell)), int(round(wrap(th)*bins/(2*math.pi))) % bins, g

    weight, follow = float(S.get('weight', 2.)), float(S.get('follow_m', 6.))
    offsets = np.arange(.2, follow+.01, .2)
    if native.lib is not None:
        # the same search in C++ (native.py); resumable for the same time slices
        search = native.CornerSearch(
            pose, prims, [go[0], go[1], mv[0], mv[1], hv[0], hv[1], h2, lat_lo, lat_hi, a_lo, a_hi, tol],
            dict(radius=R, weight=weight, xy_cell=xy_cell, step_len=L, w_reverse=W['reverse'], w_gear=W['gear_change'],
                 unknown_reject=P['unknown_body_reject'], max_s=S.get('max_s', 3.), bins=bins,
                 max_expand=S.get('max_expand', 6000)),
            hard, floor, relax_m, geom.keepout_pts, (wx0, wy0, nx, ny), checks, unknown, geom.body_pts, geom.sweep_pts,
            offsets)
        result = search.step(slice_s)
        while result is None:
            yield None
            result = search.step(slice_s)
        steps, info = result
        if not steps:
            yield None, info
            return
        yield from _corner_path(pose, prims, steps, info, L, R, gentle, follow, C)
        return
    t0, spent = time.perf_counter(), 0.
    nodes = [(tuple(pose), 0, 0., 0., -1, -1, 0)]          # pose, gear, cost, length, parent, primitive, sweep bits
    heap = [(weight*heuristic(*pose), 0)]
    closed = set()
    info = dict(expanded=0, keepout=0, reverse=0, unknown=0)
    found = None
    while heap and found is None and info['expanded'] < S.get('max_expand', 6000) and \
            spent+time.perf_counter()-t0 < S.get('max_s', 3.):
        if slice_s is not None and time.perf_counter()-t0 >= slice_s:
            spent += time.perf_counter()-t0
            yield None
            t0 = time.perf_counter()
        _, i = heapq.heappop(heap)
        (x0, y0, t_), gear, cost, length, _, prim, sweep = nodes[i]
        k0 = key(x0, y0, t_, gear)
        if k0 in closed:
            continue
        closed.add(k0)
        info['expanded'] += 1
        cs, sn = math.cos(t_), math.sin(t_)
        for pi, (g, k, loc, sl) in enumerate(prims):
            q = np.column_stack((x0+loc[:, 0]*cs-loc[:, 1]*sn, y0+loc[:, 0]*sn+loc[:, 1]*cs, t_+loc[:, 2]))
            end = q[-1]
            if key(*end, g) in closed:
                continue
            if hard.hits(q, geom.keepout_pts, floor, length+sl, relax_m).any():
                info['keepout'] += 1
                continue
            bits = sweep
            if g < 0:
                ok = True
                for pts, allowed in checks:
                    idx = window(*place(q, pts)).ravel()
                    if (idx < 0).any():
                        ok = False
                        break
                    miss = np.unique(idx[~allowed[idx]])
                    if len(miss) and not all((sweep >> int(m)) & 1 for m in miss):
                        ok = False
                        break
                if not ok:
                    info['reverse'] += 1
                    continue
            else:
                idx = window(*place(q, geom.body_pts))
                if (idx < 0).any() or (unknown[idx].mean(axis=1) > P['unknown_body_reject']).any():
                    info['unknown'] += 1
                    continue
                idx = window(*place(q, geom.sweep_pts))
                mask = np.zeros(nx*ny, np.uint8)
                mask[idx[idx >= 0]] = 1
                bits = sweep | int.from_bytes(np.packbits(mask, bitorder='little').tobytes(), 'little')
            step = L if g > 0 else L*(1.+W['reverse'])
            if gear and gear != g:
                step += W['gear_change']
            if prim >= 0 and prims[prim][1] != k:
                step += .1
            nodes.append((tuple(end), g, cost+step, length+L, i, pi, bits))
            j = len(nodes)-1
            dx, dy = end[0]-go[0], end[1]-go[1]
            lat, along = dx*mv[0]+dy*mv[1], dx*hv[0]+dy*hv[1]
            if g > 0 and abs(wrap(end[2]-h2)) <= tol and lat_lo <= lat <= lat_hi and a_lo <= along <= a_hi:
                ahead = end[:2]+offsets[:, None]*np.array([math.cos(end[2]), math.sin(end[2])])
                if not hard.hits(np.column_stack((ahead, np.full(len(ahead), end[2]))), geom.keepout_pts).any():
                    found = j
                    break
            heapq.heappush(heap, (cost+step+weight*heuristic(*end), j))
    info['seconds'] = round(spent+time.perf_counter()-t0, 3)
    if found is None:
        yield None, info
        return
    chain = []
    while nodes[found][4] >= 0:
        chain.append(found)
        found = nodes[found][4]
    steps = [(nodes[nodes[j][4]][0], nodes[j][5]) for j in reversed(chain)]
    yield from _corner_path(pose, prims, steps, info, L, R, gentle, follow, C)


def _corner_path(pose, prims, steps, info, L, R, gentle, follow, C):
    """The searched turn as path segments: steps [(parent pose, primitive index)] from the start pose."""
    runs, words = [], []
    for (x0, y0, t_), pi in steps:
        g, k, loc, _ = prims[pi]
        cs, sn = math.cos(t_), math.sin(t_)
        q = np.column_stack((x0+loc[:, 0]*cs-loc[:, 1]*sn, y0+loc[:, 0]*sn+loc[:, 1]*cs, t_+loc[:, 2]))
        w = ('S' if not k else ('L' if k > 0 else 'R')+('' if abs(k) > 1.5/gentle else 'g'))+('+' if g > 0 else '-')
        if words and words[-1][0] == w:
            words[-1][1] += L
        else:
            words.append([w, L])
        if runs and runs[-1][0] == g:
            runs[-1][1].append(q)
        else:
            runs.append((g, [np.asarray(runs[-1][1][-1][-1:] if runs else [pose], float), q]))
    path = []
    for g, parts in runs:
        a = np.vstack(parts)
        path.append(segment(a[:, :2], a[:, 2], g, g > 0, C['v_turn_cut'] if g > 0 else C['v_reverse'], 'CORNER'))
    end = path[-1]
    h = float(end['yaw'][-1])
    ahead = end['xy'][-1]+np.arange(0., follow+.01, .2)[:, None]*np.array([math.cos(h), math.sin(h)])
    path.append(segment(ahead, np.full(len(ahead), h), 1, True, C['v_harvest'], 'CORNER_FOLLOW'))
    info['word'] = ' '.join('%s%.0f' % (w, l) for w, l in words)
    info['radius'] = R
    yield path, info


def route_hops(grid, geom, cfg, pose, goal, clearance, kind='ROUTE', inflate_m=None):
    """Route for a target no direct Reeds–Shepp connection reaches safely or cheaply (another field piece behind a
    ridge, the far side of a field, an entry across standing crop). A* on planning.route.cell_m cells over observed
    ground: harvested/road at cost 1, standing crop at route.crop_cost (it would be crushed), unknown and impassable
    ground grown by inflate_m (default the vehicle half width + clearance) excluded. The cells become route.hop_m
    Reeds–Shepp hops (forward preferred). The caller checks the returned segments like any connection and may
    retry with inflate_m = route_reach(geom) (the whole footprint swings out in turns); None if no route exists."""
    R = cfg['planning'].get('route', {})
    cell = R.get('cell_m', 1.)
    margin = R.get('margin_m', 30.)
    p0, p1 = np.asarray(pose[:2], float), np.asarray(goal[:2], float)
    lo = np.minimum(p0, p1)-margin
    n = np.ceil((np.maximum(p0, p1)+margin-lo)/cell).astype(int)
    sub = max(1, int(round(cell/grid.cell)))
    xs = lo[0]+(np.arange(n[0]*sub)+.5)*cell/sub
    ys = lo[1]+(np.arange(n[1]*sub)+.5)*cell/sub
    X, Y = np.meshgrid(xs, ys)
    C = grid.classes_at(X, Y).reshape(n[1], sub, n[0], sub)
    bad = (NOT_KNOWN_LUT[C] | (C == BLOCKED)).any(axis=(1, 3))
    cost = np.where((C == RICE).any(axis=(1, 3)), R.get('crop_cost', 8.), 1.)
    r = int(math.ceil((inflate_m if inflate_m is not None else geom.half_width+clearance+.3)/cell))
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    bad = ndi.binary_dilation(bad, structure=(xx**2+yy**2) <= r*r)
    H, W = bad.shape
    cells = [tuple(np.clip(((p-lo)//cell).astype(int)[::-1], 0, [H-1, W-1])) for p in (p0, p1)]
    for cy, cx in cells:   # the vehicle and the target may stand next to impassable ground
        bad[max(0, cy-r):cy+r+1, max(0, cx-r):cx+r+1] = False
    (sy, sx), (gy, gx) = cells
    dist = np.full(bad.shape, np.inf)
    dist[sy, sx] = 0.
    prev = np.full(H*W, -1, np.int64)
    heap = [(math.hypot(gy-sy, gx-sx), 0., sy, sx)]
    steps = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    budget = R.get('max_cells', 60000)
    while heap and budget > 0:
        _, d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        if (y, x) == (gy, gx):
            break
        budget -= 1
        for dy, dx, w in steps:
            ny, nx = y+dy, x+dx
            if 0 <= ny < H and 0 <= nx < W and not bad[ny, nx]:
                nd = d+w*.5*(cost[y, x]+cost[ny, nx])
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    prev[ny*W+nx] = y*W+x
                    heapq.heappush(heap, (nd+math.hypot(gy-ny, gx-nx), nd, ny, nx))
    if not np.isfinite(dist[gy, gx]):
        return None
    k, chain = gy*W+gx, []
    while k >= 0:
        chain.append(k)
        k = prev[k]
    pts = np.array([[(k % W+.5)*cell+lo[0], (k//W+.5)*cell+lo[1]] for k in chain[::-1]])
    # waypoints every route.hop_m along the cells, heading along the route; the last one is the goal itself
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    hop = R.get('hop_m', 6.)
    marks = [i for i in np.searchsorted(s, np.arange(hop, s[-1]-hop/2, hop))]
    poses = [tuple(pose)]
    for i in marks:
        a, b = pts[max(0, i-3)], pts[min(len(pts)-1, i+3)]
        poses.append((pts[i][0], pts[i][1], math.atan2(b[1]-a[1], b[0]-a[0])))
    poses.append(tuple(goal))
    radius = cfg['planning']['turn_radii_m'][0]
    control = cfg['control']
    path = []
    for a, b in zip(poses[:-1], poses[1:]):
        words = reeds_shepp(a, b, radius)
        if not words:
            return None
        words = min(words, key=lambda w: sum(abs(l) for _, l in w)+3*sum(-l for _, l in w if l < 0))
        for run in sample_segments(words, a, radius, step=.15):
            path.append(segment(run['xy'], run['yaw'], run['gear'], True,
                                control['v_reverse'] if run['gear'] < 0 else control['v_transit'], kind))
    return path or None



def route_reach(geom, clearance):
    """Largest distance of the keep-out footprint from C plus clearance: the route inflation at which no turn of the
    footprint can reach an excluded cell (narrower passages then have no route)."""
    return float(np.max(np.hypot(geom.keepout_pts[:, 0], geom.keepout_pts[:, 1]))) + clearance


# ---------------------------------------------------------------- behaviour planner
class Planner:
    survey_boundary = False

    def __init__(self, cfg, geom):
        self.cfg = cfg
        self.geom = geom
        self.state = 'PERCEPTION_WAIT'
        self.reason = '启动'
        self.edge_prior = None
        self.last_edge = None
        self.maneuver = None          # anchored CORNER / SEEK plan
        self.search_job = None        # corner search running over several ticks (corner_search.slice_s)
        self.last_plan_t = -1e9
        self.plan_id = 0
        self.events = []
        self.stopped_since = None
        self.row_end = None           # latched observed row end (world point + edge heading)
        self.clear_since = None
        self.blocked = False
        self.hard = None              # HardBoundary around the vehicle (rebuilt on map change)
        self.floor = None             # escape: most footprint points a path may have inside impassable cells in its first metres
        self.escape = False
        self.clearance = boundary_clearance(cfg, geom)
        self.opening = None           # narrow headland: parallel opening passes cut at this corner (world point, count)
        self.corner_from = None       # the pass (C line in world, heading, crop side) the vehicle cut into this corner
        self.avoid = None             # a place the vehicle got stuck at repeatedly: no seek target there for a while
        self.B = dict(dict(window_half_m=60., rebuild_move_m=5., escape_relax_m=6., escape_tolerance=.05,
                           shift_max_m=1.5, shift_step_m=.1,
                           shift_ramp_before_m=4., shift_ramp_after_m=2., stop_margin_m=.5),
                      **cfg['planning'].get('boundary', {}))

    def _update_hard(self, grid, pose):
        hb, B = self.hard, self.B
        if hb is None or hb.version != grid.version or math.hypot(pose[0] - hb.cx, pose[1] - hb.cy) > B['rebuild_move_m']:
            self.hard = hb = HardBoundary(grid, pose[0], pose[1], B['window_half_m'], self.clearance)
        X, Y = place([pose], self.geom.keepout_pts)
        self.escape = bool(hb.masks(X, Y)[0].any())
        sd0 = hb.clearance_at([pose], self.geom.keepout_pts)
        n0 = int(hb.overlap([pose], self.geom.keepout_pts)[0])
        self.floor = (n0 + (max(2, int(math.ceil(B['escape_tolerance'] * n0))) if n0 else 0)) if self.escape else None
        return dict(clearance=round(sd0, 3), escape=self.escape,
                    required=round(self.clearance, 3), unknown_near=None if hb.unknown_near is None else round(hb.unknown_near, 4))

    def _relax(self):
        return self.B['escape_relax_m'] if self.escape else 0.

    def _set(self, t, state, reason):
        if state != self.state:
            self.events.append(dict(t=round(t, 2), state=state, from_state=self.state, reason=reason))
        self.state = state
        self.reason = reason

    def _edge_path(self, pose, e):
        g, P, Cc = self.geom, self.cfg['planning'], self.cfg['control']
        side, a, b = e['side'], e['a'], e['b']
        off = g.edge_offset(side, P['overlap_m'])
        if e.get('outer_bank'):
            outside = min(g.body[2], g.header[2]) if side > 0 else max(g.body[3], g.header[3])
            off = side * max(side*off, -side*outside + self.clearance + self._grid.cell)
        if e['x_end'] is not None:
            x_stop = e['x_end'] - g.cutter_x + P['row_end_overrun_m']
        else:
            x_stop = max(e['x_vis'], e['x_hi']) - g.header_front + 2.0
        if e['x_block'] is not None:
            x_stop = min(x_stop, e['x_block'] - g.header_front - P['block_margin_m'])
        x_stop = max(x_stop, .6)
        xs = np.arange(0.0, x_stop + .01, .2)
        target = a + b * xs + off
        # hard boundary: move the line off impassable ground (smallest lateral shift that clears
        # the full footprint, ramped in and out); where nothing within shift_max_m clears, stop before
        B = self.B
        st, need, ok = self._boundary_shift(pose, xs, target, side)
        prof = np.zeros(len(xs))
        for j in np.flatnonzero(ok & (np.abs(need) > 1e-9)):
            dx = xs - st[j]
            # an S-shift of d with turns of the minimum radius R needs about 2*sqrt(R*d) of length: ramp at least that
            # long so the shifted line stays drivable (a 1.9 m shift over 4 m would need R ~ 1.4 m)
            reach = math.sqrt(g.min_radius * abs(need[j]))
            rb = max(B['shift_ramp_before_m'], 2.5 * reach)
            ra = max(B['shift_ramp_after_m'], 2.0 * reach)
            u = np.where(dx < 0, 1 - (-dx - .5) / rb, 1 - (dx - .5) / ra)
            u = np.clip(u, 0, 1)
            c = need[j] * u * u * (3 - 2 * u)
            prof = np.where(np.abs(c) > np.abs(prof), c, prof)
        target = target + prof
        x_lim = None if ok.all() else float(st[int(np.argmin(ok))] - 1.)
        # smooth lateral blend from the current C position into the offset line
        blend0 = max(P['edge_blend_min_m'], P['edge_blend_per_m'] * abs(off + a))
        for blend in (blend0, min(blend0, 3.), 2.):
            u = np.clip(xs / blend, 0, 1)
            s = u * u * (3 - 2 * u)
            local = np.column_stack([xs, target * s])
            dy = np.gradient(local[:, 1], xs) if len(xs) > 1 else np.zeros(1)
            yaw = wrap(pose[2] + np.arctan(dy))
            world = to_world(pose, local)
            hit = self.hard.first_hit(np.column_stack([world, yaw]), g.keepout_pts, self.floor, xs, self._relax())
            if hit is None:
                break
        if hit is not None:
            x_lim = min(x_lim if x_lim is not None else 1e9, float(xs[hit]))
        cut = None
        if x_lim is not None:
            cut = max(0., x_lim - B['stop_margin_m'])
            keep = xs <= cut + 1e-6
            xs, world, yaw = xs[keep], world[keep], yaw[keep]
            if len(xs) < 2:
                xs, world, yaw = np.array([0., .01]), to_world(pose, np.array([[0., 0.], [.01, 0.]])), np.full(2, pose[2])
        v = Cc['v_harvest'] if e['x_hi'] - e['x_lo'] >= 6 else Cc['v_harvest_low_conf']
        sg = segment(world, yaw, 1, True, v, 'EDGE')
        sg['stop_at_end'] = e['x_end'] is not None or e['x_block'] is not None or cut is not None
        sg['perception_limit_m'] = (e['x_vis'] - g.header_front - .5) if e['x_end'] is None else None
        sg['boundary'] = dict(shift_max=round(float(prof[np.argmax(np.abs(prof))]) if len(prof) else 0., 2),
                              stop_at=None if cut is None else round(cut, 2))
        return [sg], off

    def _boundary_shift(self, pose, xs, target, side):
        """Per 1 m station: smallest lateral shift of the target line (crop side first) whose full
        footprint stays out of the keep-out. Returns stations, shift, cleared."""
        B, g, hb = self.B, self.geom, self.hard
        st = np.arange(0., xs[-1] + 1e-6, 1.)
        lat = np.interp(st, xs, target)
        yr = np.arctan(np.gradient(lat, st)) if len(st) > 1 else np.zeros(1)
        need = np.zeros(len(st))
        ok = np.zeros(len(st), bool)
        n = int(round(B['shift_max_m'] / B['shift_step_m']))
        for k in range(2 * n + 1):
            todo = np.flatnonzero(~ok)
            if not len(todo):
                break
            d = ((k + 1) // 2) * B['shift_step_m'] * (side if k % 2 else -side)
            w = to_world(pose, np.column_stack([st[todo], lat[todo] + d]))
            h = hb.hits(np.column_stack([w, pose[2] + yr[todo]]), g.keepout_pts, self.floor, st[todo], self._relax())
            need[todo[~h]] = d
            ok[todo[~h]] = True
        return st, need, ok

    def _deviation(self, pose):
        best = None
        for i, sg in enumerate(self.maneuver['path'][self.maneuver['seg']:], self.maneuver['seg']):
            d = np.hypot(sg['xy'][:, 0] - pose[0], sg['xy'][:, 1] - pose[1])
            k = int(np.argmin(d))
            hd = abs(wrap(sg['yaw'][k] - pose[2]))
            if best is None or d[k] < best[0]:
                best = (float(d[k]), hd, i, k)
        return best

    def _entry_lateral(self, e, front):
        """C offset from the next edge into the crop for the corner exit: the cutter end overlap_m past a crop edge;
        along a bank the outer footprint keeps the boundary clearance (the outer-bank line of _edge_path)."""
        g, P = self.geom, self.cfg['planning']
        lat = g.half_width - P['overlap_m'] - e['side'] * g.cutter_y
        if front.get('hard_end'):
            outside = -min(g.body[2], g.header[2]) if e['side'] > 0 else max(g.body[3], g.header[3])
            lat = max(lat, outside + self.clearance + self._grid.cell)
        return lat

    def _corner_entries(self, pose, e, front):
        g, P = self.geom, self.cfg['planning']
        f0, h, m = front['f0'], front['h'], front['m']
        width = 2 * g.half_width - P['overlap_m']
        out = []
        for back in P['corner_entry_backoff_m']:
            u = width - P['corner_cut_lead_m'] - g.cutter_x - back
            p = f0 + u * front['scale'] * h + self._entry_lateral(e, front) * m
            wp = to_world(pose, p[None])[0]
            out.append((float(wp[0]), float(wp[1]), wrap(pose[2] + math.atan2(h[1], h[0]))))
        return out

    def _resumable_search(self, t, pose):
        """The corner search left running on an earlier tick, if it was resumed lately and the vehicle stands where
        it started; otherwise it is dropped. While the vehicle still rolls to a stop the search starts again each
        tick, so the turn it finds starts where the vehicle stands."""
        S, job = self.cfg['planning'].get('corner_search', {}), self.search_job
        if job is not None and (t-job['t'] > S.get('resume_gap_s', 3.) or abs(wrap(pose[2]-job['pose'][2])) > .03 or
                                math.hypot(pose[0]-job['pose'][0], pose[1]-job['pose'][1]) > S.get('resume_move_m', .05)):
            job = self.search_job = None
        return job

    def _search_corner(self, t, grid, pose, e, front):
        """No single Reeds–Shepp curve reaches the next edge: search a turn of several forward and reverse moves
        (corner_search) onto it. The exit may lie up to corner_search.lateral_band_m inside the edge line; edge
        following then moves out to the line and the corner tip stays as remaining crop."""
        S = self.cfg['planning'].get('corner_search', {})
        if not S.get('enabled') or front['assumed']:
            return None
        job = self._resumable_search(t, pose)
        if job is None:
            lat = self._entry_lateral(e, front)
            o, tip, inward = to_world(pose, np.array([front['f0'], front['f0'] + front['h'], front['f0'] + front['m']]))
            goal = dict(o=o, h=math.atan2(tip[1] - o[1], tip[0] - o[0]), m=(inward - o) / np.linalg.norm(inward - o),
                        lat=(lat, lat + S.get('lateral_band_m', 1.2)), along=tuple(S.get('along_m', (-2., 15.))))
            job = self.search_job = dict(pose=tuple(pose), goal=goal, steps=corner_search_steps(
                grid, self.geom, self.cfg, pose, goal, self.hard, self.floor, self._relax(), S.get('slice_s')))
        result = next(job['steps'])
        job['t'] = t
        if result is None:
            # Not finished within this tick's slice: the vehicle holds and the search goes on next tick.
            return dict(pending=True)
        self.search_job = None
        path, info = result
        goal = job['goal']
        self.last_plan_t = t
        if path is None:
            return dict(failed=True, why='（多点转弯搜索 %d 步未找到）' % info['expanded'])
        ev = evaluate_path(grid, self.geom, path, self.cfg, self.hard, self.floor, self._relax(), plan_sweep=True)
        if not ev['feasible']:
            return dict(failed=True, why='（多点转弯 %s 复核未通过）' % info['word'])
        self.plan_id += 1
        return dict(kind='CORNER', path=path, seg=0, eval=ev, radius=info['radius'], word=info['word'],
                    candidates=info['expanded'], feasible=1, target_heading=goal['h'], id=self.plan_id, created=t,
                    info=dict(search=info, front_assumed=False))

    def _seek_entries(self, grid, pose, min_dist=4.):
        """Nearest observed rice/opened boundary cells at least min_dist away -> entry poses with crop on the
        preferred side."""
        g, P = self.geom, self.cfg['planning']
        r = P['seek_radius_m']
        xs = np.arange(-r, r + .01, .5)
        X, Y = np.meshgrid(pose[0] + xs, pose[1] + xs, indexing='xy')
        C = grid.classes_at(X, Y)
        rice = C == RICE
        target_mask = getattr(self, 'target_crop_mask', None)
        if target_mask is not None:
            rice &= target_mask(X, Y)
        opened = OPEN_LUT[C]
        nb = np.zeros_like(opened)
        nb[1:] |= opened[:-1]
        nb[:-1] |= opened[1:]
        nb[:, 1:] |= opened[:, :-1]
        nb[:, :-1] |= opened[:, 1:]
        edge = rice & nb
        # impassable ground bounds the map: only crop inside the field region the vehicle is in counts
        fp = to_world(pose, g.keepout_pts)
        inside = self.hard.connected(X, Y, (fp[:, 0], fp[:, 1]))
        if not inside.any():     # footprint entirely inside the band: the nearest free ground around it
            ring = to_world(pose, np.array([[math.cos(q) * 3.5, math.sin(q) * 3.5] for q in np.arange(0, 6.28, .3)]))
            inside = self.hard.connected(X, Y, (ring[:, 0], ring[:, 1]))
        edge &= inside
        av = self.avoid
        if av is not None and getattr(self, '_now', 0.) < av['until']:
            edge &= np.hypot(X-av['xy'][0], Y-av['xy'][1]) > av['radius']
        iy, ix = np.nonzero(edge)
        if len(iy) < 8:
            return []
        px, py = X[iy, ix], Y[iy, ix]
        dist = np.hypot(px - pose[0], py - pose[1])
        order = np.argsort(dist)
        side = self.cfg['mission']['crop_side']
        entries, used = [], []
        for k in order:
            if dist[k] < min_dist or any(math.hypot(px[k] - q[0], py[k] - q[1]) < 8 for q in used):
                continue
            near = np.hypot(px - px[k], py - py[k]) < 3
            if near.sum() < 6:
                continue
            pts = np.column_stack([px[near], py[near]])
            cov = np.cov((pts - pts.mean(0)).T)
            w, v = np.linalg.eigh(cov)
            d = v[:, 1]
            rice_near = (np.hypot(X - px[k], Y - py[k]) < 2.5) & rice
            rc = np.array([X[rice_near].mean(), Y[rice_near].mean()]) - pts.mean(0)
            left = np.array([-d[1], d[0]])
            if np.dot(rc, left) * side < 0:
                d = -d
                left = -left
            yaw = math.atan2(d[1], d[0])
            c = pts.mean(0) + g.edge_offset(side, P['overlap_m']) * left
            entry = c - (g.cutter_x + 1.0) * d
            entries.append((float(entry[0]), float(entry[1]), yaw))
            used.append((px[k], py[k]))
            if len(entries) >= P['seek_targets']:
                break
        return entries

    def _plan_maneuver(self, t, grid, pose, kind, entries, info):
        P = self.cfg['planning']
        if not entries:
            return None
        scored = rs_candidates(grid, self.geom, self.cfg, pose, entries, P['follow_after_entry_m'], kind,
                               self.hard, self.floor, self._relax())
        self.last_plan_t = t
        # Search the sorted candidates under the same footprint policy the mission will execute.
        # A locally cheap trajectory through unseen ground must not hide the next admissible one.
        admission = getattr(self, 'candidate_admission', None)
        rejected = {}
        def admitted(path):
            reason = admission(path) if admission else None
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
            return not reason

        best = next((q for q in scored if math.isfinite(q[0]) and admitted(q[2])), None)
        if kind == 'SEEK_CROP':
            best = self._seek_route(grid, pose, entries, best, admitted)
        self.candidate_rejections = rejected
        if best is None:
            nb = sum(1 for q in scored if q[1]['boundary_hit_s'] is not None)
            nu = sum(1 for q in scored if q[1]['unknown_frac'] > P['unknown_body_reject'])
            nr = sum(q[1].get('reverse_unconfirmed', False) for q in scored)
            return dict(failed=True, candidates=len(scored), best=scored[0][1] if scored else None,
                        why='（%d 个候选：%d 个进入不可通行安全带，%d 个车体压未知过多，%d 个倒车超出已确认可通行区）' % (len(scored), nb, nu, nr))
        cost, ev, path, radius, segs = best
        self.plan_id += 1
        return dict(kind=kind, path=path, seg=0, eval=ev, radius=radius, word=''.join(k for k, _ in segs),
                    candidates=len(scored), feasible=sum(1 for q in scored if math.isfinite(q[0])),
                    target_heading=entries[0][2], id=self.plan_id, created=t, info=info)

    def _seek_route(self, grid, pose, entries, best, admitted):
        """Going to another crop edge: when no Reeds–Shepp candidate is feasible, or the best one still crushes more
        than planning.route.crush_m2 (it reverses into standing crop), also score a route over observed ground to the
        nearest entries (route_hops) and keep the cheaper."""
        P, C = self.cfg['planning'], self.cfg['control']
        R = P.get('route', {})
        if best is not None and best[1]['crushed_m2'] <= R.get('crush_m2', 10.):
            return best
        for entry in entries[:R.get('seek_entries', 2)]:
            h = np.array([math.cos(entry[2]), math.sin(entry[2])])
            xy = np.asarray(entry[:2]) + np.arange(0, P['follow_after_entry_m'] + .01, .2)[:, None] * h
            follow = segment(xy, np.full(len(xy), entry[2]), 1, True, C['v_harvest'], 'SEEK_CROP_FOLLOW')
            for inflate in (None, route_reach(self.geom, self.clearance)):
                hops = route_hops(grid, self.geom, self.cfg, pose, entry, self.clearance, 'SEEK_ROUTE', inflate)
                if hops is None:
                    continue
                path = hops + [follow]
                ev = evaluate_path(grid, self.geom, path, self.cfg, self.hard, self.floor, self._relax())
                if ev['feasible'] and admitted(path):
                    if best is None or ev['cost'] < best[0]:
                        best = (ev['cost'], ev, path, P['turn_radii_m'][0], [('ROUTE', 0.)])
                    break
        return best

    def step(self, t, grid, pose, pose_ok, pose_reason, map_ok, map_reason):
        P = self.cfg['planning']
        out = dict(edge=None, front=None, path=None, maneuver=None, header='保持', cutting=False, target_heading=None)
        if not pose_ok:
            self._set(t, 'LOCALIZATION_WAIT', pose_reason)
            self.edge_prior = None
            return out
        if not map_ok:
            self._set(t, 'PERCEPTION_WAIT', map_reason)
            return out
        self._grid = grid
        self._now = t
        out['boundary'] = self._update_hard(grid, pose)
        op = self.opening
        if op is not None and op.get('pending') is None and \
                math.hypot(pose[0] - op['world'][0], pose[1] - op['world'][1]) > P.get('opening_reset_m', 25.):
            self.opening = None        # left that place: a later visit (next lap) may open again
        e, _ = detect_edge(grid, pose, self.cfg, self.geom, self.edge_prior, self.survey_boundary)
        if e:
            self.edge_prior = dict(side=e['side'], world=e['world'])
            self.last_edge = dict(e, t=t)
        else:
            self.edge_prior = None
            e = self._remembered_edge(t, pose)
        out['edge'] = e
        man = self.maneuver
        # leave a manoeuvre once the actual vehicle runs along the new edge
        # (an opening pass runs parallel to the edge it starts on: only its final forward run may hand over)
        if man and (man.get('kind') == 'OPENING' and man['seg'] < len(man['path']) - 2 or man.get('hold')):
            pass        # a held manoeuvre (an unstick reverse-out) runs to its end, it is not handed over to the edge
        elif man and e and e['cutting_now'] and abs(wrap(e['heading'] - man['target_heading'])) < math.radians(P['exit_heading_deg']):
            off = e['a'] + self.geom.edge_offset(e['side'], P['overlap_m'])
            if abs(off) < P['exit_lateral_m'] and abs(e['b']) < math.tan(math.radians(P['exit_heading_deg'])):
                self._opening_entered(man)
                self.maneuver = man = None
        if man and man.get('kind'):
            dev = self._deviation(pose)
            done = dev[2] == len(man['path']) - 1 and dev[3] >= len(man['path'][-1]['xy']) - 3
            stale = dev[0] > P['deviation_replan_m'] or dev[1] > math.radians(P['deviation_replan_deg'])
            if done:
                self._opening_entered(man)
                retry = man.get('retry_corner')
                self.maneuver = man = None
                if retry is not None:
                    # Backed up along the driven track to make room: plan the same corner again from here.
                    return self._start_corner(t, grid, pose, retry, out, recompute=True)
            elif stale and t - self.last_plan_t >= P['replan_min_interval_s']:
                self.maneuver = man = None
                out['replan_reason'] = '实际位姿偏离计划 %.1f m / %.0f°' % (dev[0], math.degrees(dev[1]))
            elif t - man.get('checked', man['created']) >= 1.0:
                man['checked'] = t
                ev = evaluate_path(grid, self.geom, man['path'][man['seg']:], self.cfg, self.hard, self.floor, self._relax(),
                                   plan_sweep=bool(man['info'].get('search')))
                if not ev['feasible']:
                    self.maneuver = man = None
                    out['replan_reason'] = '地图更新后计划不可行'
        if man and man.get('kind'):
            out.update(path=man['path'], maneuver=man, target_heading=man['target_heading'])
            reason = '%s · RS %s · R=%.0f m · 候选 %d/%d' % (
                {'CORNER': '转角：后退+一次前进转弯',
                 'OPENING': '窄地头：向未收区平行收割第 %d 刀开辟转弯空间' % man['info'].get('pass_index', 1),
                 'REVERSE': '前进转向不可达：沿刚走过的轨迹倒车，随后重试该角',
                 'INWARD': '前进转向不可达：倒车后向作物侧收下一条刀道，随后重试该角'
                 }.get(man['kind'], '前往最近未收边'),
                man['word'], man['radius'], man['feasible'], man['candidates'])
            if man['info'].get('search'):
                reason = '转角：多点转弯（前进收割与倒车交替）· %s · 搜索 %d 步' % (man['word'], man['candidates'])
            self._set(t, man['kind'], reason)
            return self._guard(t, grid, pose, out)
        # no active manoeuvre: edge following or start one
        if e and e['side'] != 0:
            if e['x_end'] is not None:
                self.row_end = dict(world=e['end_world'], heading=e['heading'], t=t)
            elif self.row_end:
                # keep an observed row end while still running along the same edge
                lx = float(to_vehicle(pose, np.asarray([self.row_end['world']]))[0, 0])
                if abs(wrap(e['heading'] - self.row_end['heading'])) < math.radians(P['row_end_latch_deg']) and -2 < lx < 30:
                    e = dict(e, x_end=lx, end_world=self.row_end['world'], end_latched=True)
                    out['edge'] = e
                else:
                    self.row_end = None
            d_end = None if e['x_end'] is None else e['x_end'] - self.geom.cutter_x
            if d_end is not None and d_end <= P['row_end_trigger_m']:
                return self._start_corner(t, grid, pose, e, out)
            path, off = self._edge_path(pose, e)
            out.update(path=path, header='工作', cutting=True)
            bd = path[0]['boundary']
            if bd['stop_at'] is not None and bd['stop_at'] <= P['row_end_trigger_m'] + .2:
                # the boundary ends this pass like a row end: turn onto the next edge (or stop if no turn is feasible)
                x_end = self.geom.cutter_x + bd['stop_at']
                e = dict(e, x_end=x_end, boundary_end=True,
                         end_world=to_world(pose, np.array([[x_end, e['a'] + e['b'] * x_end]]))[0].tolist())
                out.update(edge=e, path=None, header='保持', cutting=False)
                return self._start_corner(t, grid, pose, e, out)
            if d_end is not None and d_end <= P['row_end_slow_m']:
                self._set(t, 'ROW_END', '地头前 %.1f m：减速割到行末' % d_end)
            else:
                lim = '' if e['x_end'] is not None else ' · 可见作物至前 %.0f m' % e['x_vis']
                spacing = '按车体与割台外廓沿道路/田埂边缘留净空' if e.get('outer_bank') else '割台重叠 %.2f m' % P['overlap_m']
                self._set(t, 'EDGE_HARVEST', '水稻在%s侧 · %s%s' % ('左' if e['side'] > 0 else '右', spacing, lim))
            if abs(bd['shift_max']) >= .05:
                self.reason += ' · 边界让位 %.1f m' % abs(bd['shift_max'])
            if bd['stop_at'] is not None:
                self.reason += ' · %.1f m 后边界停车' % bd['stop_at']
            if e.get('remembered'):
                self.reason += ' · 按记忆边界'
            return self._guard(t, grid, pose, out)
        le = self.last_edge
        if le and t - le['t'] < P['edge_memory_s'] and self.state in ('ROW_END', 'EDGE_HARVEST', 'CORNER') and (
                le['x_end'] is not None or self.row_end):
            if le['x_end'] is None:
                le = dict(le, end_world=self.row_end['world'], x_end=0.)
            return self._start_corner(t, grid, pose, le, out, recompute=True)
        if t - self.last_plan_t < P['replan_min_interval_s'] and self.state in ('SEEK_CROP', 'IDLE', 'CORNER'):
            return self._hold(t, out, self.reason)
        entries = self._seek_entries(grid, pose)
        plan = self._plan_maneuver(t, grid, pose, 'SEEK_CROP', entries, dict(entries=entries))
        if plan and not plan.get('failed'):
            self.maneuver = plan
            out.update(path=plan['path'], maneuver=plan, target_heading=plan['target_heading'])
            self._set(t, 'SEEK_CROP', '前往最近未收边 · RS %s · 候选 %d/%d' % (plan['word'], plan['feasible'], plan['candidates']))
            return self._guard(t, grid, pose, out)
        self._set(t, 'IDLE', '局部地图中没有可达的未收作物边' if not entries else
                  '未收边候选均与不可通行/未知区域冲突' + (plan or {}).get('why', ''))
        return out

    def _remembered_edge(self, t, pose):
        """Finish a row on the last observed edge when only the last metres before a seen row end are lost."""
        le, re_ = self.last_edge, self.row_end
        P = self.cfg['planning']
        if not le or not re_ or self.maneuver or t - le['t'] > P['edge_memory_finish_s']:
            return None
        line = line_in_frame(le['world'], pose)
        if line is None or abs(line[1]) > math.tan(math.radians(P['edge_max_slope_deg'])):
            return None
        lx = float(to_vehicle(pose, np.asarray([re_['world']]))[0, 0])
        if not -2 < lx < 30 or abs(wrap(pose[2] + math.atan(line[1]) - re_['heading'])) > math.radians(P['row_end_latch_deg']):
            return None
        a, b = line
        g = self.geom
        return dict(le, a=a, b=b, x_end=lx, end_world=re_['world'], heading=wrap(pose[2] + math.atan(b)), remembered=True,
                    x_block=None, x_vis=max(lx, 1.),
                    x_lo=min(le['x_lo'], 0.), x_hi=max(lx, 1.), cutting_now=lx > g.cutter_x,
                    overlap_actual=(a + b * g.cutter_x - g.right_end) if le['side'] > 0 else (g.left_end - (a + b * g.cutter_x)),
                    points_world=[])

    def _start_corner(self, t, grid, pose, e, out, recompute=False):
        P = self.cfg['planning']
        if recompute:
            e = dict(e)
            line = line_in_frame(e['world'], pose)
            if line is None or abs(line[1]) > 3:
                self._set(t, 'CORNER', '转角：上一条作物边与当前车向夹角过大，等待新观测')
                return out
            e['a'], e['b'] = line
            if e.get('end_world'):
                e['x_end'] = float(to_vehicle(pose, np.asarray([e['end_world']]))[0, 0])
        if getattr(self, 'corner_handler', None):
            strict = self.corner_handler(t, grid, pose, e, out)
            if strict is not None:
                return strict
        if t - self.last_plan_t < P['replan_min_interval_s'] and self.state == 'CORNER':
            return self._hold(t, out, self.reason)
        cf = self.corner_from
        if cf is None or t - cf['t'] > P.get('opening_from_s', 180.) or \
                math.hypot(pose[0] - cf['at'][0], pose[1] - cf['at'][1]) > P.get('opening_same_corner_m', 15.):
            self.corner_from = self._pass_geometry(t, pose, e)     # first approach to this corner: the incoming pass
        front = detect_front(grid, pose, e, self.geom, self.cfg)
        out['front'] = front
        job = self._resumable_search(t, pose)
        if job is not None:                      # the Reeds–Shepp candidates failed when this search started
            plan = dict(failed=True, why=job['rs_why'])
        else:
            entries = self._corner_entries(pose, e, front)
            plan = self._plan_maneuver(t, grid, pose, 'CORNER', entries, dict(front_assumed=front['assumed']))
        if not plan or plan.get('failed'):
            searched = self._search_corner(t, grid, pose, e, front)
            if searched is not None and searched.get('pending'):
                self.search_job.setdefault('rs_why', (plan or {}).get('why', ''))
                self._set(t, 'CORNER', '行末转角：多点转弯搜索中，停车等待')
                return out
            if searched is not None:
                plan = searched if not searched.get('failed') else \
                    dict(plan or {}, failed=True, why=(plan or {}).get('why', '') + searched['why'])
        if plan and not plan.get('failed'):
            self.maneuver = plan
            self.row_end = None
            self.opening = None
            out.update(path=plan['path'], maneuver=plan, target_heading=plan['target_heading'])
            if plan['info'].get('search'):
                self._set(t, 'CORNER', '行末转角：多点转弯 %s（搜索 %d 步）' % (plan['word'], plan['candidates']))
            else:
                self._set(t, 'CORNER', '行末转角：RS %s · R=%.0f m%s' % (plan['word'], plan['radius'],
                                                                   ' · 下一边推定' if front['assumed'] else ''))
            return self._guard(t, grid, pose, out)
        why = (plan or {}).get('why', '')
        if getattr(self, 'reverse_handler', None):
            # Kinematically unreachable from here: back up along the driven track and plan this corner again.
            backed = self.reverse_handler(t, grid, pose, e, out, why)
            if backed is not None:
                return self._guard(t, grid, pose, backed)
        opened = self._start_opening(t, grid, pose, e, out, why)
        if opened is not None:
            return opened
        sought = self._seek_elsewhere(t, grid, pose, out, why)
        if sought is not None:
            return sought
        self._set(t, 'CORNER', '转角候选均不可行：需要三刀开割准备或人工确认空间' + why)
        return out

    def _seek_elsewhere(self, t, grid, pose, out, why):
        """Boxed-in corner (no turn, no opening pass): continue at another uncut crop edge instead of standing
        still; this corner's crop is left for a later approach from another side or the cleanup round."""
        P = self.cfg['planning']
        # the distance limit applies before the nearest targets are taken (filtering the nearest few afterwards
        # left nothing in a boxed corner: all of them lay within a few metres)
        av = self.avoid
        far = P.get('seek_elsewhere_min_m', 12.)
        if av is not None and t < av['until']:
            far = max(far, av['seek_min'])
        entries = self._seek_entries(grid, pose, far)
        plan = self._plan_maneuver(t, grid, pose, 'SEEK_CROP', entries, dict(entries=entries, from_corner=True))
        if not plan or plan.get('failed'):
            return None
        self.maneuver = plan
        self.row_end = None
        out.update(path=plan['path'], maneuver=plan, target_heading=plan['target_heading'])
        self._set(t, 'SEEK_CROP', '转角与平行开辟均不可行%s：先去其他未收边（RS %s）' % (why, plan['word']))
        return self._guard(t, grid, pose, out)

    def _pass_geometry(self, t, pose, e):
        """The pass being cut along edge e: its C line point at the vehicle, heading and crop side (world)."""
        off = e['a'] + self.geom.edge_offset(e['side'], self.cfg['planning']['overlap_m'])
        o = to_world(pose, np.array([[0., off]]))[0]
        return dict(o=[float(o[0]), float(o[1])], h=wrap(pose[2] + math.atan(e['b'])), side=int(e['side']), t=t,
                    at=[float(pose[0]), float(pose[1])])

    def _opening_entered(self, man):
        """An opening pass counts once the vehicle actually reached the new lane (handover or end of plan);
        a plan dropped on the way (deviation, map change) is planned again with the same pass index."""
        op = self.opening
        if man and man.get('kind') == 'OPENING' and op is not None and op.get('pending') == man['id']:
            op['count'] += 1
            op['pending'] = None

    def _start_opening(self, t, grid, pose, e, out, why):
        """Narrow headland (no feasible turn inside the hard boundary): cut one more pass parallel to the
        current one, one swath further into the unharvested crop, starting behind the vehicle (reverse along
        the harvested strip, then an S-shift into the crop). Edge following then finishes that pass to the
        row end and the corner is tried again with the opened space. Passes continue while the next lane still
        has standing crop near the corner, at most opening_passes_max per corner."""
        P, g = self.cfg['planning'], self.geom
        nmax = int(P.get('opening_passes_max', 3))
        if not e.get('side') or nmax <= 0:
            return None
        end = e.get('end_world')
        if end is None:
            end = to_world(pose, np.array([[e.get('x_end') or 0., e['a']]]))[0].tolist()
        op = self.opening
        if op is None or math.hypot(end[0] - op['world'][0], end[1] - op['world'][1]) > P.get('opening_same_corner_m', 15.):
            op = self.opening = dict(world=list(end), count=0)
        if op['count'] >= nmax:
            return None
        if 'geo' not in op:
            # Parallel passes follow the pass that ran INTO the corner (frozen for this corner), not whatever edge the
            # vehicle sees after it started turning: back up along it and cut the next swath into the crop.
            cf = self.corner_from
            near = cf is not None and t - cf['t'] < P.get('opening_from_s', 180.) and \
                math.hypot(pose[0] - cf['at'][0], pose[1] - cf['at'][1]) < P.get('opening_same_corner_m', 15.) * 2
            op['geo'] = dict(cf) if near else self._pass_geometry(t, pose, e)
        geo = op['geo']
        stride = 2 * g.half_width - P['overlap_m']
        h = geo['h']
        d = np.array([math.cos(h), math.sin(h)])
        n = geo['side'] * np.array([-math.sin(h), math.cos(h)])
        k = op['count'] + 1
        # lane start behind the vehicle (reverse along the harvested strip, then S into the crop) or ahead of it
        # (forward S-shift through standing crop, header cutting) when the corner is boxed in behind as well
        ref = np.asarray(geo['o']) + (np.asarray(pose[:2]) - np.asarray(geo['at'])) @ d * d
        backoff = [float(b) for b in P.get('opening_backoff_m', [12., 16., 9.])]
        forward = [float(f) for f in P.get('opening_forward_m', [10., 14., 7.])]
        # a lane without standing crop near the corner opens nothing: the opening ends there (seek elsewhere)
        left = np.array([-math.sin(h), math.cos(h)])
        A, L = np.meshgrid(np.arange(-max(backoff), max(forward) + .01, .5),
                           np.arange(-(g.half_width - .1), g.half_width - .1 + .01, .5))
        strip = ref + k * stride * n + g.cutter_y * left + A.reshape(-1, 1) * d + L.reshape(-1, 1) * left
        if (grid.classes_at(strip[:, 0], strip[:, 1]) == RICE).sum() * .25 < P.get('opening_min_crop_m2', 2.):
            return None
        entries = []
        for along in [-b for b in backoff] + forward:
            wp = ref + along * d + k * stride * n
            entries.append((float(wp[0]), float(wp[1]), h))
        plan = self._plan_maneuver(t, grid, pose, 'OPENING', entries, dict(pass_index=op['count'] + 1, corner=op['world']))
        if not plan or plan.get('failed'):
            return None
        op['pending'] = plan['id']
        self.maneuver = plan
        self.row_end = None
        out.update(path=plan['path'], maneuver=plan, target_heading=plan['target_heading'])
        self._set(t, 'OPENING', '窄地头转角无解%s：向未收区平行收割第 %d/%d 刀开辟转弯空间 · RS %s' % (
            why, op['count'] + 1, nmax, plan['word']))
        return self._guard(t, grid, pose, out)

    def _hold(self, t, out, reason):
        self._set(t, self.state, reason)
        return out

    def _guard(self, t, grid, pose, out):
        """Hard stop if the next metres of the active gear run would bring the footprint into the
        impassable keep-out (a footprint already inside may only move away: escape floor)."""
        path = out.get('path')
        if not path:
            return out
        P = self.cfg['planning']
        g = self.geom
        hdr = to_world(pose, g.header_pts)
        out['header_on_blocked'] = int((grid.classes_at(hdr[:, 0], hdr[:, 1]) == BLOCKED).sum())
        sg = path[out['maneuver']['seg'] if out.get('maneuver') else 0]
        d = np.hypot(sg['xy'][:, 0] - pose[0], sg['xy'][:, 1] - pose[1])
        s0 = sg['s'][int(np.argmin(d))]
        sel = (sg['s'] >= s0 + .2) & (sg['s'] <= s0 + P['guard_distance_m'])
        hit_s = None
        clear = None
        if sel.sum() >= 1:
            poses = np.column_stack([sg['xy'][sel], sg['yaw'][sel]])
            s_rel = sg['s'][sel] - s0
            k = self.hard.first_hit(poses, g.keepout_pts, self.floor, s_rel, self._relax())
            hit_s = None if k is None else float(s_rel[k])
            clear = self.hard.clearance_at(poses[::2], g.keepout_pts)
        out['guard'] = dict(hit_s=hit_s, path_clearance=None if clear is None else round(clear, 3))
        # zero tolerance on entry; release after a persistent clear
        if hit_s is not None:
            self.clear_since = None
            self.blocked = True
        else:
            self.clear_since = self.clear_since if self.clear_since is not None else t
            if t - self.clear_since >= P['guard_release_s']:
                self.blocked = False
        if self.blocked:
            self._set(t, 'OBSTACLE_STOP', ('边界硬约束：前方 %.1f m 车体/割台将进入不可通行安全带（%.2f m）' % (hit_s, self.clearance))
                      if hit_s is not None else '边界硬约束：等待前方持续无安全带冲突后再走')
            out['stop'] = True
            if out.get('maneuver') and hit_s is not None:
                self.maneuver = None        # the map changed under the plan: replan at the next opportunity
        elif self.escape:
            self.reason += ' · 实际车体在边界安全带内，先驶离'
        return out


# ---------------------------------------------------------------- dual-track tracking controller
class TrackController:
    def __init__(self, cfg, geom):
        from . import C8_MAX_SPEED_MPS
        self.cfg = cfg
        self.geom = geom
        # hard ceiling on the commanded speed, whatever a segment, route or profile asks for
        self.v_limit = min(C8_MAX_SPEED_MPS, float(cfg['control'].get('v_max_mps', C8_MAX_SPEED_MPS)))
        self.v = 0.
        self.w = 0.
        self.seg = 0
        self.plan_key = None
        self.stop_since = None
        self.last_t = None
        self.k_prev = 0
        self.return_started = None

    def _locate(self, pose, sg):
        d = np.hypot(sg['xy'][:, 0] - pose[0], sg['xy'][:, 1] - pose[1])
        k = int(np.argmin(d))
        return k, float(sg['s'][-1] - sg['s'][k])

    def step(self, t, pose, plan, actual_v, v_cap=None):
        """v_cap: upper speed bound from the runtime (0 = slow down to a stop while still tracking the path,
        used when the latest plan is older than its lease)."""
        C = self.cfg['control']
        dt = .1 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        info = dict(target=None, gear=0, kappa=0., d_remaining=None, lookahead=None, seg=None, segs=0, note='')
        path = plan.get('path')
        v_target, kappa = 0., 0.
        if path and not plan.get('stop'):
            # the same manoeuvre keeps its segment / stop-confirmation state even when the plan arrives as a new
            # object (planning in another process); edge-following paths are new every planning tick
            man = plan.get('maneuver')
            key = (('M', man.get('id'), man.get('created', man.get('entered')), len(path)) if man
                   else (id(path[0]), len(path)))
            if key != self.plan_key:
                self.plan_key = key
                self.seg = plan['maneuver']['seg'] if plan.get('maneuver') else 0
                self.stop_since = None
                self.return_started = None
                speed_profile(path, C)
            sg = path[self.seg]
            k, rem = self._locate(pose, sg)
            gear_hold = False
            # same-gear joints are passed through; a gear change needs a confirmed stop
            while self.seg < len(path) - 1 and rem < C['segment_switch_m']:
                nxt = path[self.seg + 1]
                if nxt['gear'] == sg['gear']:
                    self.seg += 1
                elif abs(self.v) < .02 and abs(actual_v) < C['stop_speed_mps']:
                    self.stop_since = self.stop_since or t
                    info['note'] = '换向：停车确认 %.1f/%.1f s' % (t - self.stop_since, C['stop_confirm_s'])
                    if t - self.stop_since < C['stop_confirm_s']:
                        gear_hold = True
                        break
                    self.seg += 1
                    self.stop_since = None
                    info['note'] = '换向已确认，进入%s段' % ('前进' if nxt['gear'] > 0 else '后退')
                else:
                    self.stop_since = None
                    gear_hold = True
                    info['note'] = '换向前减速至停车'
                    break
                sg = path[self.seg]
                k, rem = self._locate(pose, sg)
            if plan.get('maneuver'):
                plan['maneuver']['seg'] = self.seg
            last = self.seg == len(path) - 1
            g = sg['gear']
            Ld = C['lookahead_reverse'] if g < 0 else min(
                C['lookahead_max'], max(C['lookahead_min'], C['lookahead_base'] + C['lookahead_gain'] * abs(self.v)))
            if (g < 0 and sg['kind']=='OUTER_RETRACE') or sg['kind']=='OUTER_BYPASS':
                # Track the measured return or mapped corner arc within the vehicle lateral error target.
                Ld = min(Ld, math.sqrt(2*self.geom.min_radius*max(self.geom.lateral_error,.02)))
            target_s = sg['s'][k] + Ld
            if target_s <= sg['s'][-1]:
                j = int(np.searchsorted(sg['s'], target_s))
                tp = sg['xy'][min(j, len(sg['xy']) - 1)]
            else:
                over = target_s - sg['s'][-1]
                tp = sg['xy'][-1] + g * over * np.array([math.cos(sg['yaw'][-1]), math.sin(sg['yaw'][-1])])
            lt = to_vehicle(pose, tp[None])[0]
            dd = float(lt @ lt)
            kmax = 1 / max(self.geom.min_radius, 1e-3)
            kappa = float(np.clip(2 * lt[1] / dd if dd > 1e-6 else 0., -kmax, kmax))
            heading_err = abs(wrap(sg['yaw'][k] - pose[2]))
            stop_end = (last and sg.get('stop_at_end', False)) or (not last and path[self.seg + 1]['gear'] != g)
            vmax = sg['vmax']
            if 'v_profile' in sg:
                # planned speed profile at the current station (curvature is already max-filtered +-0.6 m ahead;
                # the stop into a gear change is completed by the stop/switch logic below)
                vmax = min(vmax, float(sg['v_profile'][k]))
            if v_cap is not None:
                vmax = min(vmax, max(0., float(v_cap)))
            if stop_end:
                vmax = min(vmax, math.sqrt(max(0., 2 * C['decel'] * max(0., rem - sg.get('stop_buffer_m', .15)))))
            if sg.get('perception_limit_m') is not None:
                vmax = min(vmax, math.sqrt(max(0., 2 * C['decel'] * max(0., sg['perception_limit_m']))))
            vmax = min(vmax, sg['vmax'] * (1 - .55 * min(1., abs(kappa) * self.geom.min_radius)))
            if heading_err > math.radians(C['max_heading_err_deg']):
                vmax = 0.
                info['note'] = '车头与路径夹角 %.0f°：不原地转向，等待重规划' % math.degrees(heading_err)
            if g < 0 and sg['kind']=='OUTER_RETRACE' and 'measured_times' in sg:
                # Replay measured motion, slowed uniformly so the original stop becomes
                # a bounded reverse start. Pursuit rounds off bends and widens a narrow
                # incoming swath even when its reference samples are exact.
                times = sg['measured_times']
                ref = sg['measured_return']
                if self.return_started is None:
                    _, interval, fraction = measured_projection(np.asarray(pose), ref)
                    station_time = times[interval]+fraction*(times[interval+1]-times[interval])
                    self.return_started = t-2*station_time
                elapsed = min(times[-1], (t-self.return_started+dt)*.5)
                j = min(len(times)-2, max(0, int(np.searchsorted(times,elapsed,side='right'))-1))
                u = np.clip((elapsed-times[j])/max(times[j+1]-times[j],1e-9),0.,1.)
                target = measured_pose(ref[j],ref[j+1],u)
                local = to_vehicle(pose,target[:2])
                angle = wrap(target[2]-pose[2])
                travel = np.linalg.norm(local)/np.sinc(angle/(2*np.pi))
                replay_v = travel/dt if local[0]<0 else 0.
                kappa = float(np.clip(-angle/max(travel,1e-12),-kmax,kmax))
                vmax = min(vmax,replay_v)
                tp = target[:2]
            v_target = 0. if gear_hold else g * min(self.v_limit, max(0., vmax))
            info.update(v_profile=float(sg['v_profile'][k]) if 'v_profile' in sg else None,
                        t_plan=float(sg['t_profile'][k]) if 't_profile' in sg else None)
            info.update(target=tp.tolist(), gear=g, kappa=kappa, d_remaining=rem, lookahead=Ld, seg=self.seg,
                        segs=len(path), heading_err_deg=math.degrees(heading_err), cut=sg['cut'], kind=sg['kind'])
        else:
            self.plan_key = None
        # rate limits; no pivot turn: |omega| <= |v| / Rmin
        dv = float(np.clip(v_target - self.v, -C['decel'] * dt, C['accel'] * dt))
        if self.v != 0 and np.sign(v_target) != np.sign(self.v) and v_target != 0:
            dv = float(np.clip(-self.v, -C['decel'] * dt, C['decel'] * dt))
        self.v += dv
        if abs(self.v) < 1e-3 and v_target == 0:
            self.v = 0.
        w_target = self.v * kappa
        self.w += float(np.clip(w_target - self.w, -C['alpha_max'] * dt, C['alpha_max'] * dt))
        lim = abs(self.v) / self.geom.min_radius
        self.w = float(np.clip(self.w, -lim, lim))
        b = self.geom.gauge
        vl, vr = self.v - b * self.w / 2, self.v + b * self.w / 2
        return dict(v=self.v, w=self.w, v_left=vl, v_right=vr, v_target=v_target,
                    radius=(self.v / self.w if abs(self.w) > 1e-4 else None), **info)


def c8_preview(vl, vr, cfg, geom):
    """Dry-run mirror of protocol.hpp map_tracks()+encode(); measured gauge, example speed map."""
    p = cfg['c8_preview']
    lin = .5 * (vl + vr)
    ang = (vr - vl) / geom.gauge
    valid = math.isfinite(lin) and math.isfinite(ang) and abs(ang) <= abs(lin) / geom.min_radius + 1e-9 and not (
        abs(lin) <= p['linear_deadband'] and abs(ang) > p['angular_deadband'])
    fwd = rev = steer = 0
    if valid and abs(lin) > p['linear_deadband']:
        def lookup(s, speeds, reqs):
            return int(round(float(np.interp(min(max(s, 0), speeds[-1]), speeds, reqs))))
        if lin > 0:
            fwd = lookup(lin, p['forward_speeds'], p['forward_requests'])
        else:
            rev = lookup(-lin, p['reverse_speeds'], p['reverse_requests'])
        direction = ang * (p['reverse_steering_sign'] if lin < 0 else 1)
        if abs(direction) > p['angular_deadband']:
            steer = 0x01 if direction > 0 else 0x10
    walk = [fwd & 255, fwd >> 8, rev & 255, rev >> 8]
    return dict(valid=valid, forward=fwd, reverse=rev, steer=steer,
                walk='18FF0360  ' + ' '.join('%02X' % b for b in walk) + ' HB HH 00 00',
                steer_frame='18FF0160  %02X 00 00 00 00 00 00 00' % steer)
