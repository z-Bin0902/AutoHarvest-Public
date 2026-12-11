"""Continuous semantic layer derived from the raw online map. Raw observations are never changed.

Steps, each seeing the previous step's labels:
  1. ISLAND  small patches -> the class that surrounds them (e.g. 'harvested' dots inside standing rice)
  2. VOTE    confidence-weighted 5x5 majority for ragged single cells (never into/out of impassable)
  3. OCC     impassable occupancy kept as observed but made regular (no line fitting, user rule 2026-10-31):
             stray labels contradicted by the cell's own history removed, cells mostly seen as impassable
             kept, specks removed, pinholes / narrow notches closed, small enclosed holes filled
  4. EDGE    rice / opened-ground boundary snapped to fitted straight segments
  5. HOLE    small unobserved pockets enclosed by one class
Executed header sweep / track traversal are facts and are never relabelled; large unobserved areas
stay unknown. Every changed cell carries a reason code so planners can treat inferred cells separately.
"""
import math

import numpy as np
from scipy import ndimage as ndi

from . import planning_core as pc

KEEP, ISLAND, VOTE, RIDGE, EDGE, HOLE, OCC = 0, 1, 2, 3, 4, 5, 6
REASONS = {ISLAND: '小斑块并入周围类别', VOTE: '邻域多数修正', EDGE: '收获边界直线拟合', HOLE: '小空洞填补',
           OCC: '不可通行占据规整'}
CLASSES = np.array([pc.RICE, pc.ROAD, pc.HARVESTED, pc.BLOCKED])
DEFAULTS = dict(island_max_m2={pc.RICE: 1.5, pc.HARVESTED: 1.5, pc.ROAD: 1.0}, island_ring_share=0.7, island_observed=0.5,
                blocked_speck_cells=3, blocked_speck_conf=0.85, vote_window=5, vote_share=0.65,
                ridge_band_m=0.6, ridge_min_len_m=4.0, ridge_min_cells=24, ridge_gap_m=8.0, ridge_force_gap_m=3.0,
                ridge_width_m=(0.5, 3.0), ridge_lines=16, ridge_trim_m=1.0, ridge_min_coverage=0.35, ridge_flank_ratio=0.5, ridge_min_density=0.3, ridge_bin_m=2.0,
                edge_band_m=0.4, edge_snap_m=0.75, edge_min_len_m=4.0, edge_min_cells=16, edge_gap_m=3.0, edge_lines=24,
                hole_radius_cells=3, strong_conf=0.9, seed=0,
                occ_history=3.0, occ_speck_m2=0.5, occ_close_m=0.5, occ_hole_m2=4.0)
OPENED = (pc.HARVESTED, pc.ROAD)


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _relabel_components(lab, comp, ids, targets, reason, code):
    lut = np.full(comp.max() + 1, -1, np.int16)
    lut[ids] = targets
    m = lut[comp] >= 0
    lab[m] = lut[comp][m]
    reason[m] = code
    return int(m.sum())


def _neighbour_counts(lab):
    return {int(j): ndi.uniform_filter((lab == j).astype(np.float32), 3, mode='constant') * 9 for j in CLASSES}


def _islands(lab, conf, fixed, unobs, reason, cell, P):
    changed = 0
    N = _neighbour_counts(lab)
    Nun = ndi.uniform_filter(unobs.astype(np.float32), 3, mode='constant') * 9
    for k in (pc.RICE, pc.HARVESTED, pc.ROAD, pc.BLOCKED):
        comp, n = ndi.label(lab == k, structure=np.ones((3, 3)))
        if not n:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        if k == pc.BLOCKED:
            peak = ndi.maximum(conf, comp, np.arange(1, n + 1))
            small = np.flatnonzero((sizes <= P['blocked_speck_cells']) & (np.asarray(peak) < P['blocked_speck_conf'])) + 1
        else:
            small = np.flatnonzero(sizes * cell * cell < P['island_max_m2'][k]) + 1
        if not len(small):
            continue
        others = [int(j) for j in CLASSES if j != k]
        adj = np.stack([np.asarray(ndi.sum(N[j], comp, small)) for j in others])
        tot = adj.sum(0)
        un = np.asarray(ndi.sum(Nun, comp, small))
        share = adj.max(0) / np.maximum(tot, 1e-9)
        observed = tot / np.maximum(tot + un, 1e-9)
        touch_fixed = np.asarray(ndi.maximum(fixed.astype(np.uint8), comp, small)) > 0
        ok = (share >= P['island_ring_share']) & (observed >= P['island_observed']) & ~touch_fixed & (tot > 0)
        if k != pc.BLOCKED:
            ok &= np.array(others)[adj.argmax(0)] != pc.BLOCKED   # never grow obstacles from speckle
        if ok.any():
            changed += _relabel_components(lab, comp, small[ok], np.array(others)[adj.argmax(0)][ok], reason, ISLAND)
    return changed


def _vote(lab, conf, fixed, unobs, reason, P):
    w = np.where(unobs, 0., np.maximum(conf, .3)).astype(np.float32)
    V = np.stack([ndi.uniform_filter(((lab == j) * w).astype(np.float32), P['vote_window'], mode='constant') for j in CLASSES])
    tot = V.sum(0)
    best = CLASSES[V.argmax(0)]
    share = V.max(0) / np.maximum(tot, 1e-9)
    own = np.zeros_like(share)
    for i, j in enumerate(CLASSES):
        m = lab == j
        own[m] = V[i][m] / np.maximum(tot[m], 1e-9)
    cand = (~unobs & ~fixed & (lab != pc.BLOCKED) & (best != pc.BLOCKED) & (best != lab)
            & (share >= P['vote_share']) & (own <= 1 - P['vote_share']))
    lab[cand] = best[cand]
    reason[cand] = VOTE
    return int(cand.sum())


def fit_lines(points, band, min_len, min_cells, max_lines, gap, cell, seed=0):
    """Sequential RANSAC; each line is split into runs at gaps larger than `gap`."""
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(points))
    out = []
    for _ in range(max_lines):
        if len(remaining) < min_cells:
            break
        pts = points[remaining]
        score = pts if len(pts) <= 6000 else pts[rng.choice(len(pts), 6000, replace=False)]
        i = rng.integers(0, len(pts), 600)
        j = rng.integers(0, len(pts), 600)
        d = pts[j] - pts[i]
        L = np.hypot(d[:, 0], d[:, 1])
        keep = L >= max(1.0, min_len / 2)
        if not keep.any():
            break
        u = d[keep] / L[keep, None]
        p0 = pts[i[keep]]
        nrm = np.stack([-u[:, 1], u[:, 0]], 1)
        counts = pc.native.line_inliers(p0, nrm, score, band)
        if counts is None:
            dist = np.einsum('hk,hnk->hn', nrm, score[None, :, :] - p0[:, None, :])
            counts = (np.abs(dist) <= band).sum(1)
        h = int(np.argmax(counts))
        inl = np.abs((pts - p0[h]) @ nrm[h]) <= band
        if inl.sum() < min_cells:
            break
        q = pts[inl]
        c = q.mean(0)
        w, vec = np.linalg.eigh(np.cov(q.T))
        ux, nx = vec[:, 1], vec[:, 0]
        lat = (pts - c) @ nx
        inl = np.abs(lat) <= band * 1.25
        s = (pts[inl] - c) @ ux
        order = np.argsort(s)
        ss = s[order]
        cuts = np.flatnonzero(np.diff(ss) > gap) + 1
        for run in np.split(np.arange(len(ss)), cuts):
            if len(run) >= min_cells and ss[run[-1]] - ss[run[0]] >= min_len:
                out.append(dict(c=c, u=ux, n=nx, s0=float(ss[run[0]]), s1=float(ss[run[-1]]), s=ss[run].copy(),
                                lat=lat[inl][order][run].copy(), count=int(len(run))))
        remaining = remaining[~inl]
    return out


def _cells_near(shape, origin, cell, line, s_pad, lat_max):
    """Cell indices whose centres lie in the run's rectangle; returns (iy, ix, s, lat)."""
    c, u, n = line['c'], line['u'], line['n']
    corners = np.array([c + u * (line['s0'] - s_pad) + n * a for a in (-lat_max, lat_max)] +
                       [c + u * (line['s1'] + s_pad) + n * a for a in (-lat_max, lat_max)])
    lo = np.floor((corners.min(0) - origin) / cell).astype(int) - 1
    hi = np.ceil((corners.max(0) - origin) / cell).astype(int) + 1
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(hi[0], shape[1] - 1), min(hi[1], shape[0] - 1)
    if x1 < x0 or y1 < y0:
        return (np.empty(0, int),) * 2 + (np.empty(0),) * 2
    iy, ix = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    xy = np.stack([origin[0] + (ix + .5) * cell, origin[1] + (iy + .5) * cell], -1) - c
    s = xy @ u
    lat = xy @ n
    m = (s >= line['s0'] - s_pad) & (s <= line['s1'] + s_pad) & (np.abs(lat) <= lat_max)
    return iy[m], ix[m], s[m], lat[m]


def _ridges(lab, conf, fixed, unobs, reason, origin, cell, P, stats):
    iy, ix = np.nonzero(lab == pc.BLOCKED)
    if len(iy) < P['ridge_min_cells']:
        return 0
    pts = np.column_stack([origin[0] + (ix + .5) * cell, origin[1] + (iy + .5) * cell])
    lines = fit_lines(pts, P['ridge_band_m'], P['ridge_min_len_m'], P['ridge_min_cells'], P['ridge_lines'],
                      P['ridge_gap_m'], cell, P['seed'])
    changed = 0
    w0, w1 = P['ridge_width_m']
    lab0 = lab.copy()   # evidence before any line is filled, so the order of lines cannot inflate it
    for ln in lines:
        # width and centre from all impassable cells across the run (wider than the fit band)
        cy, cx, s, lat = _cells_near(lab.shape, origin, cell, ln, 0., 2.0)
        blk = lab0[cy, cx] == pc.BLOCKED
        if blk.sum() < 4:
            continue
        mid = float(np.median(lat[blk]))
        width = float(np.clip(np.percentile(lat[blk], 95) - np.percentile(lat[blk], 5) + cell, w0, w1))
        # a real ridge is a dense, isolated band; scattered impassable noise is about as dense beside the line
        coverage = len(np.unique(np.floor(ln['s'] / .5))) * .5 / max(.5, ln['s1'] - ln['s0'])

        def densities(mid, width):
            fy, fx, fs, flat = _cells_near(lab.shape, origin, cell, ln, 0., width / 2 + 3.0 + abs(mid))
            d = np.abs(flat - mid)
            fb = lab0[fy, fx] == pc.BLOCKED
            flank = (d > width / 2 + .5) & (d <= width / 2 + 3.0)
            return (fb[d <= width / 2].mean() if (d <= width / 2).any() else 0.), (fb[flank].mean() if flank.any() else 0.)
        dens_band, dens_flank = densities(mid, width)
        if dens_band < P['ridge_min_density']:
            # thin feature: width from the fitted inliers only
            mid = float(np.median(ln['lat']))
            width = float(np.clip(np.percentile(ln['lat'], 90) - np.percentile(ln['lat'], 10) + cell, w0, w1))
            dens_band, dens_flank = densities(mid, width)
        # far-range LiDAR rings leave sparse collinear dots; a ridge fills most of its band
        if (coverage < P['ridge_min_coverage'] or dens_band < P['ridge_min_density']
                or dens_flank > P['ridge_flank_ratio'] * dens_band):
            stats['ridges_rejected'].append(dict(length_m=round(ln['s1'] - ln['s0'], 1), coverage=round(coverage, 2),
                                                 band_density=round(float(dens_band), 2), flank_density=round(float(dens_flank), 2)))
            continue
        cy, cx, s, lat = _cells_near(lab.shape, origin, cell, ln, cell, width / 2 + P['ridge_trim_m'] + abs(mid))
        inside = np.abs(lat - mid) <= width / 2
        # local evidence: only stretches between dense 2 m bins (at most ridge_gap_m apart) are completed
        b = P['ridge_bin_m']
        bins = np.floor((s - ln['s0']) / b).astype(int)
        bins -= bins.min()
        tot = np.bincount(bins[inside], minlength=bins.max() + 1)
        hit = np.bincount(bins[inside & (lab0[cy, cx] == pc.BLOCKED)], minlength=bins.max() + 1)
        dense = np.flatnonzero(hit >= np.maximum(1, P['ridge_min_density'] * tot))
        if len(dense) < 2:
            continue
        valid = np.zeros(bins.max() + 1, bool)
        segs = np.split(dense, np.flatnonzero(np.diff(dense) * b > P['ridge_gap_m']) + 1)
        segs = [g for g in segs if (g[-1] - g[0] + 1) * b >= P['ridge_min_len_m']]
        for g in segs:
            valid[g[0]:g[-1] + 1] = True
        if not valid.any():
            continue
        inrun = valid[bins]
        # gap length around each cell along the run
        k = np.clip(np.searchsorted(ln['s'], s), 1, len(ln['s']) - 1)
        gap = ln['s'][k] - ln['s'][k - 1]
        cur = lab[cy, cx]
        weak = unobs[cy, cx] | (conf[cy, cx] < P['strong_conf'])
        fill = inside & inrun & (cur != pc.BLOCKED) & (cur != pc.ROAD) & ~fixed[cy, cx] & (weak | (gap <= P['ridge_force_gap_m']))
        lab[cy[fill], cx[fill]] = pc.BLOCKED
        reason[cy[fill], cx[fill]] = RIDGE
        # trim ragged low-confidence impassable cells just outside the fitted band
        trim = ~inside & inrun & (cur == pc.BLOCKED) & (conf[cy, cx] < P['strong_conf']) & ~fixed[cy, cx]
        if trim.any():
            ty, tx = cy[trim], cx[trim]
            nb = np.stack([ndi.uniform_filter((lab == j).astype(np.float32), 5, mode='constant')[ty, tx] for j in (pc.RICE, pc.ROAD, pc.HARVESTED)])
            ok = nb.max(0) > 0
            lab[ty[ok], tx[ok]] = np.array([pc.RICE, pc.ROAD, pc.HARVESTED])[nb.argmax(0)[ok]]
            reason[ty[ok], tx[ok]] = RIDGE
            changed += int(ok.sum())
        changed += int(fill.sum())
        bridged = float(np.sum(np.clip(np.diff(ln['s']) - cell, 0, None)))
        stats['ridges'].append(dict(length_m=round(float(valid.sum() * b), 2), segments=len(segs), width_m=round(width, 2), cells=ln['count'],
                                    bridged_m=round(bridged, 2), filled_cells=int(fill.sum()), coverage=round(coverage, 2),
                                    band_density=round(float(dens_band), 2), flank_density=round(float(dens_flank), 2),
                                    start=np.round(ln['c'] + ln['u'] * ln['s0'], 2).tolist(),
                                    end=np.round(ln['c'] + ln['u'] * ln['s1'], 2).tolist()))
    return changed


def _occupancy(lab, conf, fixed, ev, tall, reason, cell, P, stats):
    """Regular impassable occupancy without changing what is there (no line fitting).

    history  a low impassable label on a cell reported passable far more often (ev <= -h) is a stray
             label and goes; a cell reported impassable far more often (ev >= +h) next to impassable stays
             impassable although the latest frame says otherwise. Tall machines (tall) are never removed.
    specks   impassable components below occ_speck_m2 without such history become the surrounding class
    close    morphological closing (disk occ_close_m): pinholes, cracks and notches narrower than about
             2 x occ_close_m are filled, never on cells with a passable history, roads or executed cells
    holes    enclosed non-impassable pockets up to occ_hole_m2 inside impassable ground are filled
    """
    h = P['occ_history']
    occ0 = lab == pc.BLOCKED
    passable_hist = ev <= -h
    blocked_hist = ev >= h
    out = dict(stray_removed=0, history_kept=0, specks=0, closed=0, holes=0)

    def to_nearest_open(m):
        """Relabel cells m with the class of the nearest rice/road/harvested cell."""
        open_ = np.isin(lab, (pc.RICE, pc.ROAD, pc.HARVESTED))
        if not m.any() or not open_.any():
            return 0
        idx = ndi.distance_transform_edt(~open_, return_distances=False, return_indices=True)
        lab[m] = lab[idx[0][m], idx[1][m]]
        reason[m] = OCC
        return int(m.sum())
    # history
    out['stray_removed'] = to_nearest_open(occ0 & passable_hist & ~tall & ~fixed)
    occ = lab == pc.BLOCKED
    eligible = blocked_hist & ~fixed & (lab != pc.ROAD)
    keep = ndi.binary_propagation(occ, structure=np.ones((3, 3), bool), mask=occ | eligible) & ~occ
    lab[keep] = pc.BLOCKED
    reason[keep] = OCC
    out['history_kept'] = int(keep.sum())
    # specks
    occ = lab == pc.BLOCKED
    comp, n = ndi.label(occ, structure=np.ones((3, 3)))
    if n:
        idx = np.arange(1, n + 1)
        sizes = np.bincount(comp.ravel(), minlength=n + 1)[1:]
        sup = np.asarray(ndi.maximum((blocked_hist | tall | fixed).astype(np.uint8), comp, idx)) > 0
        small = idx[(sizes * cell * cell < P['occ_speck_m2']) & ~sup]
        if len(small):
            to_nearest_open(np.isin(comp, small))
            out['specks'] = int(len(small))
    # close pinholes / narrow notches
    occ = lab == pc.BLOCKED
    r = max(1, int(round(P['occ_close_m'] / cell)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= r * r
    pad = np.pad(occ, r + 1)
    closed = ndi.binary_closing(pad, disk)[r + 1:-r - 1, r + 1:-r - 1]
    fill = closed & ~occ & ~passable_hist & ~fixed & (lab != pc.ROAD)
    lab[fill] = pc.BLOCKED
    reason[fill] = OCC
    out['closed'] = int(fill.sum())
    # one-cell dents left at the mouth of a closed notch: >= 5 of 8 neighbours impassable
    for _ in range(2):
        occ = lab == pc.BLOCKED
        nb = ndi.convolve(occ.astype(np.uint8), np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8), mode='constant')
        dent = ~occ & (nb >= 5) & ~passable_hist & ~fixed & (lab != pc.ROAD)
        if not dent.any():
            break
        lab[dent] = pc.BLOCKED
        reason[dent] = OCC
        out['closed'] += int(dent.sum())
    # small enclosed holes
    occ = lab == pc.BLOCKED
    holes = ndi.binary_fill_holes(occ) & ~occ
    comp, n = ndi.label(holes)
    if n:
        sizes = np.bincount(comp.ravel(), minlength=n + 1)[1:]
        small = np.arange(1, n + 1)[sizes * cell * cell <= P['occ_hole_m2']]
        m = np.isin(comp, small) & ~passable_hist & ~fixed & (lab != pc.ROAD)
        lab[m] = pc.BLOCKED
        reason[m] = OCC
        out['holes'] = int(m.sum())
    stats['occupancy'] = out
    return sum(out.values())


def _edges(lab, fixed, unobs, reason, origin, cell, P, stats):
    rice = lab == pc.RICE
    opened = np.isin(lab, OPENED)
    nb_open = np.zeros_like(rice)
    nb_open[1:] |= opened[:-1]
    nb_open[:-1] |= opened[1:]
    nb_open[:, 1:] |= opened[:, :-1]
    nb_open[:, :-1] |= opened[:, 1:]
    iy, ix = np.nonzero(rice & nb_open)
    if len(iy) < P['edge_min_cells']:
        return 0
    pts = np.column_stack([origin[0] + (ix + .5) * cell, origin[1] + (iy + .5) * cell])
    lines = fit_lines(pts, P['edge_band_m'], P['edge_min_len_m'], P['edge_min_cells'], P['edge_lines'],
                      P['edge_gap_m'], cell, P['seed'] + 1)
    changed = 0
    for ln in lines:
        cy, cx, s, lat = _cells_near(lab.shape, origin, cell, ln, .5, 2.0)
        cur = lab[cy, cx]
        r, o = cur == pc.RICE, np.isin(cur, OPENED)
        if r.sum() < 4 or o.sum() < 4:
            continue
        side = 1. if lat[r].mean() > lat[o].mean() else -1.
        offset = float(np.median(ln['lat']))
        band = np.abs(lat - offset) <= P['edge_snap_m']
        target = np.where((lat - offset) * side > 0, pc.RICE, pc.HARVESTED)
        cand = band & np.isin(cur, (pc.RICE, pc.HARVESTED)) & ~fixed[cy, cx] & (cur != target)
        lab[cy[cand], cx[cand]] = target[cand]
        reason[cy[cand], cx[cand]] = EDGE
        changed += int(cand.sum())
        stats['edges'].append(dict(length_m=round(ln['s1'] - ln['s0'], 2), cells=ln['count'],
                                   rms_before_m=round(float(np.sqrt(np.mean((ln['lat'] - offset) ** 2))), 3),
                                   relabelled=int(cand.sum())))
    return changed


def _holes(lab, unobs, reason, P):
    r = P['hole_radius_cells']
    claims = np.zeros(lab.shape, np.int8)
    winner = np.zeros(lab.shape, np.uint8)
    for j in CLASSES:
        closed = ndi.binary_closing(lab == j, structure=_disk(r))
        m = closed & unobs
        claims += m
        winner[m] = j
    fill = unobs & (claims == 1)
    lab[fill] = winner[fill]
    reason[fill] = HOLE
    return int(fill.sum())


def regularize_window(grid, x, y, t, half_m=48., commit_m=40., params=None):
    """Regularize a square window around (x, y) of a PlanningGrid; commit only the inner part
    (the rim lacks context). Causal: uses the grid as it stands at t."""
    c = grid.cell
    ix0 = max(0, int(math.floor((x - half_m) / c)) - grid.k0[0])
    iy0 = max(0, int(math.floor((y - half_m) / c)) - grid.k0[1])
    ix1 = min(grid.shape[1], int(math.ceil((x + half_m) / c)) - grid.k0[0])
    iy1 = min(grid.shape[0], int(math.ceil((y + half_m) / c)) - grid.k0[1])
    if ix1 - ix0 < 8 or iy1 - iy0 < 8:
        return None
    iy, ix = np.mgrid[iy0:iy1, ix0:ix1]
    raw = grid.raw_effective(iy, ix)
    sl = (slice(iy0, iy1), slice(ix0, ix1))
    executed = (grid.t_sweep[sl] > grid.t_obs[sl]) | (grid.t_trav[sl] > grid.t_obs[sl])
    origin = ((ix0 + grid.k0[0]) * c, (iy0 + grid.k0[1]) * c)
    reg, reason, stats = regularize(raw, grid.conf[sl], executed, origin, c, params, grid.ev[sl], grid.tall[sl])
    k = int(round((half_m - commit_m) / c))
    inner = (slice(k, reg.shape[0] - k), slice(k, reg.shape[1] - k))
    gy, gx = iy[inner], ix[inner]
    grid.reg[gy, gx] = reg[inner]
    grid.reg_reason[gy, gx] = reason[inner]
    grid.t_reg[gy, gx] = t
    grid._recolor(gy, gx)
    grid.version += 1
    stats['committed_changed'] = int((reason[inner] != 0).sum())
    return stats


def regularize(cls, conf, executed, origin, cell=.25, params=None, ev=None, tall=None):
    """cls: effective classes (window); conf: observation confidence; executed: sweep/track facts.
    origin: world (x, y) of the window's lower-left corner; ev / tall: observation history of the cells
    (PlanningGrid.ev / .tall; none = no history). Returns (classes, reason, stats)."""
    P = dict(DEFAULTS, **(params or {}))
    lab = cls.copy()
    lab[np.isin(lab, (pc.SWEPT, pc.TRAVERSED))] = pc.HARVESTED
    unobs = pc.NOT_KNOWN_LUT[lab]
    fixed = executed.astype(bool)
    conf = np.where(unobs, 0., conf).astype(np.float32)
    conf[fixed] = 1.
    reason = np.zeros(lab.shape, np.uint8)
    stats = dict(edges=[], occupancy={})
    ev = np.zeros(lab.shape, np.float32) if ev is None else ev
    tall = np.zeros(lab.shape, bool) if tall is None else tall
    before = {int(k): int(ndi.label(lab == k, structure=np.ones((3, 3)))[1]) for k in CLASSES}
    stats['changed'] = dict(island=_islands(lab, conf, fixed, unobs, reason, cell, P),
                            vote=_vote(lab, conf, fixed, unobs, reason, P))
    unobs = pc.NOT_KNOWN_LUT[lab]
    stats['changed']['occupancy'] = _occupancy(lab, conf, fixed, ev, tall, reason, cell, P, stats)
    stats['changed']['edge'] = _edges(lab, fixed, unobs, reason, np.asarray(origin, float), cell, P, stats)
    unobs = pc.NOT_KNOWN_LUT[lab]
    stats['changed']['hole'] = _holes(lab, unobs, reason, P)
    stats['components_before'] = {pc.CLASS_NAMES[k]: v for k, v in before.items()}
    stats['components_after'] = {pc.CLASS_NAMES[int(k)]: int(ndi.label(lab == k, structure=np.ones((3, 3)))[1]) for k in CLASSES}
    out = np.where(fixed, cls, lab).astype(np.uint8)
    return out, reason, stats
