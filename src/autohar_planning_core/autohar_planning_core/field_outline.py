"""Spatial tests for a surveyed exterior ring in local east/north metres."""
import numpy as np
from scipy import ndimage

NEIGHBOURS = np.ones((3, 3), bool)


def crossings(vertices, y):
    end = np.roll(vertices, 1, axis=0)
    hits = (vertices[:, 1] > y) != (end[:, 1] > y)
    a, b = vertices[hits], end[hits]
    return np.sort(a[:, 0] + (y-a[:, 1]) * (b[:, 0]-a[:, 0]) / (b[:, 1]-a[:, 1]))


def distance_to_ring(vertices, xy):
    a = np.asarray(vertices, dtype=float)
    d = np.roll(a, -1, axis=0) - a
    p = np.asarray(xy)[:2] - a
    u = np.clip(np.sum(p*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1e-20), 0., 1.)
    return float(np.linalg.norm(p-u[:, None]*d, axis=1).min())


def contains(vertices, xy):
    """Half-open ray crossings, including positions on the boundary for lookup."""
    a = np.asarray(vertices, dtype=float)
    return bool(distance_to_ring(a, xy) < 1e-6 or np.count_nonzero(crossings(a, xy[1]) > xy[0]) % 2)


def rasterize(vertices, grid):
    """Test cell centres against the actual concave ring; the polygon supplies no semantic labels."""
    v = np.asarray(vertices, dtype=float)
    mask = np.zeros(grid.shape, dtype=bool)
    y_bounds = np.array([v[:, 1].min(), v[:, 1].max()])
    lo, hi = np.clip(np.ceil(y_bounds/grid.cell
                             - grid.k0[1] - .5).astype(int), 0, grid.shape[0])
    for iy in range(lo, hi):
        xs = crossings(v, (iy+grid.k0[1]+.5)*grid.cell)
        columns = np.clip(np.ceil(xs/grid.cell-grid.k0[0]-.5).astype(int), 0, grid.shape[1])
        for left, right in columns.reshape(-1, 2):
            mask[iy, left:right] = True
    return mask


def solid(region):
    """The region with every corner-only contact filled in (two cells that touch at a corner get the two cells
    between them) and the holes that closes: its outline is one simple contour."""
    r = region.copy()
    while True:
        a, b, c, d = r[:-1, :-1], r[:-1, 1:], r[1:, :-1], r[1:, 1:]
        pinch = (a & d & ~b & ~c) | (b & c & ~a & ~d)
        if not pinch.any():
            return ndimage.binary_fill_holes(r)
        for part in (a, b, c, d):
            part |= pinch


def select_at(grid, components, pose, entry_reach, passable):
    """Prefer containment. Outside the crop require one candidate reachable over observed entry ground."""
    if pose is None:
        return None, False
    x, y = np.floor(np.asarray(pose[:2])/grid.cell).astype(int)-grid.k0
    contained = [i for i, (sl, _, region, _) in enumerate(components)
                 if sl[0].start <= y < sl[0].stop and sl[1].start <= x < sl[1].stop
                 and region[y-sl[0].start, x-sl[1].start]]
    if contained:
        return (contained[0] if len(contained)==1 else None), len(contained)>1
    if entry_reach <= 0 or not (0 <= y < grid.shape[0] and 0 <= x < grid.shape[1] and passable[y, x]):
        return None, False
    n = int(np.ceil(entry_reach/grid.cell))
    y0, y1 = max(0, y-n), min(grid.shape[0], y+n+1)
    x0, x1 = max(0, x-n), min(grid.shape[1], x+n+1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx-x)**2 + (yy-y)**2 <= (entry_reach/grid.cell)**2
    labels, _ = ndimage.label(passable[y0:y1, x0:x1] & disk)
    reachable = ndimage.binary_dilation(labels == labels[y-y0, x-x0]) & disk
    near = []
    for i, (sl, crop, _, _) in enumerate(components):
        sy, sx = sl
        iy, jy = max(y0,sy.start), min(y1,sy.stop)
        ix, jx = max(x0,sx.start), min(x1,sx.stop)
        if iy < jy and ix < jx and (reachable[iy-y0:jy-y0, ix-x0:jx-x0]
                                    & crop[iy-sy.start:jy-sy.start, ix-sx.start:jx-sx.start]).any():
            near.append(i)
    return (near[0] if len(near)==1 else None), len(near)>1
