"""C++ hot loops of planning_core (planning_native.cpp), loaded with ctypes like the semantic mapping's native modules.

The library is compiled with g++ on first use and cached by source hash (AUTOHAR_NATIVE_CACHE, default
~/.cache/autohar_planning_core). Without a compiler, or with AUTOHAR_NATIVE=0, `lib` is None and planning_core runs its
Python reference, which gives the same results bit for bit (test_native.py compares both). `status` says which runs.
"""
import ctypes as C
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name('planning_native.cpp')
FLAGS = ['-O3', '-std=c++17', '-fPIC', '-shared', '-ffp-contract=off']   # no fused multiply-add: numpy's rounding

lib = None
status = 'python (not loaded)'

P, I64, F64 = C.c_void_p, C.c_int64, C.c_double


class GridView(C.Structure):
    _fields_ = [('cls', P), ('t_obs', P), ('t_sweep', P), ('t_trav', P), ('reg', P), ('t_reg', P), ('harvested', P),
                ('ny', I64), ('nx', I64), ('k0x', I64), ('k0y', I64), ('use_reg', I64), ('cell', F64)]


class HardView(C.Structure):
    _fields_ = [('forbidden', P), ('blocked', P), ('forbidden_row', I64), ('blocked_row', I64), ('h', I64), ('w', I64),
                ('ix0', I64), ('iy0', I64), ('gk0x', I64), ('gk0y', I64), ('gny', I64), ('gnx', I64), ('cell', F64)]


class CSInput(C.Structure):
    _fields_ = [('start', P), ('n_prims', I64), ('n_steps', I64), ('prim_g', P), ('prim_k', P), ('prim_loc', P),
                ('prim_sl', P), ('goal', P), ('radius', F64), ('weight', F64), ('xy_cell', F64), ('step_len', F64),
                ('w_reverse', F64), ('w_gear', F64), ('unknown_reject', F64), ('max_s', F64), ('bins', I64),
                ('max_expand', I64), ('n_ahead', I64), ('ahead', P), ('hard', HardView), ('use_floor', I64),
                ('floor', F64), ('relax', F64), ('n_keepout', I64), ('keepout', P), ('wx0', I64), ('wy0', I64),
                ('nx', I64), ('ny', I64), ('n_checks', I64), ('check_n', P), ('check_pts', P), ('check_ok', P),
                ('unknown', P), ('n_body', I64), ('body', P), ('n_sweep', I64), ('sweep', P)]


def _build():
    tag = hashlib.sha256(SOURCE.read_bytes() + ' '.join(FLAGS).encode()).hexdigest()[:16]
    cache = Path(os.environ.get('AUTOHAR_NATIVE_CACHE') or Path.home() / '.cache' / 'autohar_planning_core')
    path = cache / ('libplanning_native_%s.so' % tag)
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix='.so', dir=cache)
        os.close(fd)
        try:
            subprocess.run(['g++', *FLAGS, str(SOURCE), '-o', tmp], check=True, capture_output=True, timeout=600)
            os.replace(tmp, path)          # atomic: parallel processes may build at the same time
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return path, tag


def load():
    global lib, status
    if os.environ.get('AUTOHAR_NATIVE', '1') == '0':
        lib, status = None, 'python (AUTOHAR_NATIVE=0)'
        return lib
    try:
        path, tag = _build()
        L = C.CDLL(str(path))
    except Exception as e:                # no compiler or a failed build: the Python reference runs
        detail = getattr(e, 'stderr', b'') or b''
        lib, status = None, 'python (native unavailable: %s %s)' % (type(e).__name__, detail.decode(errors='replace')[:200])
        return lib
    L.pc_line_inliers.argtypes = [I64, I64, P, P, P, F64, P]
    L.pc_line_inliers.restype = None
    L.pc_effective.argtypes = [C.POINTER(GridView), I64, P, P, P]
    L.pc_effective.restype = C.c_int
    L.pc_classes_at.argtypes = [C.POINTER(GridView), I64, P, P, P]
    L.pc_hits.argtypes = [C.POINTER(HardView), I64, P, I64, P, I64, F64, P, F64, P]
    L.pc_clearance.argtypes = [C.POINTER(HardView), P, I64, I64, P, I64, P]
    L.pc_clearance.restype = F64
    L.pc_sample_segments.argtypes = [I64, P, P, P, P, F64, P]
    L.pc_sweep_blocked.argtypes = [I64, P, I64, P, P, I64, P, F64, F64, F64]
    L.pc_sweep_blocked.restype = C.c_int
    L.pc_cs_create.argtypes = [C.POINTER(CSInput)]
    L.pc_cs_create.restype = P
    L.pc_cs_step.argtypes = [P, F64]
    L.pc_cs_step.restype = C.c_int
    L.pc_cs_info.argtypes = [P, P, P]
    L.pc_cs_chain.argtypes = [P, P, P]
    L.pc_cs_chain.restype = I64
    L.pc_cs_destroy.argtypes = [P]
    lib, status = L, 'c++ ' + tag
    return lib


def _ptr(a):
    return a.ctypes.data


def _c(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


def line_inliers(origins, normals, points, band):
    """RANSAC counts; unsupported dtypes keep the original NumPy arithmetic."""
    if lib is None or any(a.dtype != np.float64 for a in (origins, normals, points)):
        return None
    origins, normals, points = [_c(a, np.float64) for a in (origins, normals, points)]
    if origins.ndim != 2 or origins.shape[1] != 2 or normals.shape != origins.shape or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError('Line scoring requires matching N x 2 arrays')
    counts = np.empty(len(origins), np.int64)
    lib.pc_line_inliers(len(origins), len(points), _ptr(origins), _ptr(normals), _ptr(points), band, _ptr(counts))
    return counts


def _grid_view(grid, harvested):
    arrays = [grid.cls, grid.t_obs, grid.t_sweep, grid.t_trav, grid.reg, grid.t_reg]
    dtypes = [np.uint8, np.float32, np.float32, np.float32, np.uint8, np.float32]
    if harvested is not None:
        arrays.append(harvested.view(np.uint8) if harvested.dtype == np.bool_ else harvested)
        dtypes.append(np.uint8)
    for a, d in zip(arrays, dtypes):
        if a.dtype != d or not a.flags.c_contiguous or a.shape[:2] != grid.shape:
            return None
    v = GridView(*[_ptr(a) for a in arrays[:6]], _ptr(arrays[6]) if harvested is not None else None,
                 grid.shape[0], grid.shape[1], int(grid.k0[0]), int(grid.k0[1]), int(bool(grid.use_reg)), float(grid.cell))
    return v, arrays


def effective(grid, iy, ix, harvested):
    """PlanningGrid.effective; None when the grid's layout or an index does not fit (the caller runs Python)."""
    gv = _grid_view(grid, harvested)
    if gv is None:
        return None
    iy, ix = np.broadcast_arrays(np.asarray(iy), np.asarray(ix))
    shape = iy.shape
    iy, ix = _c(iy.ravel(), np.int64), _c(ix.ravel(), np.int64)
    out = np.empty(len(iy), np.uint8)
    if lib.pc_effective(C.byref(gv[0]), len(iy), _ptr(iy), _ptr(ix), _ptr(out)) != 0:
        return None
    return out.reshape(shape)


def classes_at(grid, x, y, harvested):
    gv = _grid_view(grid, harvested)
    if gv is None:
        return None
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    shape = x.shape
    x, y = _c(x.ravel(), np.float64), _c(y.ravel(), np.float64)
    out = np.empty(len(x), np.uint8)
    lib.pc_classes_at(C.byref(gv[0]), len(x), _ptr(x), _ptr(y), _ptr(out))
    return out.reshape(shape)


def _bytes_2d(a):
    """(base pointer, row stride) of a 2-D bool/uint8 array whose rows are contiguous (a window view into the grid)."""
    a = a.view(np.uint8) if a.dtype == np.bool_ else a
    if a.dtype != np.uint8 or a.ndim != 2 or (a.shape[1] > 1 and a.strides[1] != 1):
        a = np.ascontiguousarray(a, np.uint8)
    return a, (a.strides[0] if a.shape[0] > 1 else a.shape[1])


def hard_view(hard):
    grid = hard.grid
    f, fr = _bytes_2d(hard.forbidden)
    b, br = _bytes_2d(hard.blocked)
    v = HardView(_ptr(f), _ptr(b), fr, br, hard.shape[0], hard.shape[1], int(hard.ix0), int(hard.iy0),
                 int(grid.k0[0]), int(grid.k0[1]), int(grid.shape[0]), int(grid.shape[1]), float(grid.cell))
    return v, (f, b)


def hits(hard, poses, local, floor, s, relax_m):
    poses = _c(np.asarray(poses, float).reshape(-1, 3), np.float64)
    local = _c(local, np.float64)
    v, keep = hard_view(hard)
    use_floor = relax_m > 0 and s is not None and floor is not None
    sv = _c(np.broadcast_to(np.asarray(s, float), (len(poses),)), np.float64) if use_floor else None
    out = np.empty(len(poses), np.uint8)
    lib.pc_hits(C.byref(v), len(poses), _ptr(poses), len(local), _ptr(local), int(use_floor),
                float(floor) if use_floor else 0., _ptr(sv) if use_floor else None, float(relax_m), _ptr(out))
    return out.astype(bool)


def clearance(hard, poses, local):
    """HardBoundary.clearance_at."""
    poses = _c(np.asarray(poses, float).reshape(-1, 3), np.float64)
    local = _c(local, np.float64)
    v, keep = hard_view(hard)
    sd = hard.sd if hard.sd.dtype == np.float32 and hard.sd.strides[-1] == 4 else np.ascontiguousarray(hard.sd, np.float32)
    row = sd.strides[0] // 4 if sd.shape[0] > 1 else sd.shape[1]
    return float(lib.pc_clearance(C.byref(v), _ptr(sd), row, len(poses), _ptr(poses), len(local), _ptr(local)))


_STEER = {'S': 0, 'L': 1, 'R': 2}


def sample_segments(segs, counts, start, radius):
    """sample_segments' poses (1 + sum(counts) rows of x, y, yaw)."""
    steer = np.array([_STEER[k] for k, _ in segs], np.int64)
    length = np.array([l for _, l in segs], np.float64)
    n = np.array(counts, np.int64)
    out = np.empty((1+int(n.sum()), 3), np.float64)
    start = _c(np.asarray(start, float)[:3], np.float64)
    lib.pc_sample_segments(len(steer), _ptr(steer), _ptr(length), _ptr(n), _ptr(start), float(radius), _ptr(out))
    return out


def sweep_blocked(cells, starts, ends, rects, half, radius, cell):
    """footprint_on_ground's motion loop: does any motion starts[i] -> ends[i] sweep over one of the cells?"""
    cells, starts, ends = _c(cells, np.float64), _c(starts, np.float64), _c(ends, np.float64)
    rects = _c(np.asarray(rects, float).reshape(-1, 4), np.float64)
    return bool(lib.pc_sweep_blocked(len(cells), _ptr(cells), len(starts), _ptr(starts), _ptr(ends), len(rects),
                                     _ptr(rects), float(half), float(radius), float(cell)))


class CornerSearch:
    """corner_search_steps' hybrid A* in C++: step(slice_s) -> None while the slice is spent, else (chain, info) with
    chain [(parent pose, primitive index)] from the start (empty if nothing was found)."""
    def __init__(self, start, prims, goal, consts, hard, floor, relax_m, keepout, window, checks, unknown, body, sweep,
                 ahead):
        g = np.array([p[0] for p in prims], np.int64)
        k = np.array([p[1] for p in prims], np.float64)
        loc = _c(np.stack([p[2] for p in prims]), np.float64)
        sl = _c(np.stack([p[3] for p in prims]), np.float64)
        hv, hard_arrays = hard_view(hard)
        check_n = np.array([len(p) for p, _ in checks], np.int64)
        check_pts = _c(np.vstack([p for p, _ in checks]), np.float64)
        check_ok = _c(np.vstack([a for _, a in checks]), np.uint8)
        start, goal, ahead = _c(start, np.float64), _c(goal, np.float64), _c(ahead, np.float64)
        keepout, unknown = _c(keepout, np.float64), _c(unknown, np.uint8)
        body, sweep = _c(body, np.float64), _c(sweep, np.float64)
        use_floor = relax_m > 0 and floor is not None
        wx0, wy0, nx, ny = window
        inp = CSInput(_ptr(start), len(g), loc.shape[1], _ptr(g), _ptr(k), _ptr(loc), _ptr(sl), _ptr(goal),
                      consts['radius'], consts['weight'], consts['xy_cell'], consts['step_len'], consts['w_reverse'],
                      consts['w_gear'], consts['unknown_reject'], consts['max_s'], consts['bins'], consts['max_expand'],
                      len(ahead), _ptr(ahead), hv, int(use_floor), float(floor) if use_floor else 0., float(relax_m),
                      len(keepout), _ptr(keepout), wx0, wy0, nx, ny, len(check_n), _ptr(check_n), _ptr(check_pts),
                      _ptr(check_ok), _ptr(unknown), len(body), _ptr(body), len(sweep), _ptr(sweep))
        self.handle = lib.pc_cs_create(C.byref(inp))     # copies everything it needs

    def step(self, slice_s=None):
        state = lib.pc_cs_step(self.handle, -1. if slice_s is None else float(slice_s))
        if state == 0:
            return None
        counts, seconds = np.zeros(4, np.int64), np.zeros(1, np.float64)
        lib.pc_cs_info(self.handle, _ptr(counts), _ptr(seconds))
        info = dict(expanded=int(counts[0]), keepout=int(counts[1]), reverse=int(counts[2]), unknown=int(counts[3]),
                    seconds=round(float(seconds[0]), 3))
        chain = []
        if state == 1:
            n = lib.pc_cs_chain(self.handle, None, None)
            parents, prims = np.zeros((n, 3), np.float64), np.zeros(n, np.int64)
            lib.pc_cs_chain(self.handle, _ptr(parents), _ptr(prims))
            chain = [(tuple(p), int(q)) for p, q in zip(parents, prims)]
        return chain, info

    def __del__(self):
        if getattr(self, 'handle', None) and lib is not None:
            lib.pc_cs_destroy(self.handle)
            self.handle = None


load()
