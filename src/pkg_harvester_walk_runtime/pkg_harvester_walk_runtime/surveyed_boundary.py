"""LandStar boundary import. Datum/projection selection is not an alignment confirmation."""
import argparse
import csv
import ctypes as C
import ctypes.util
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .field_maps import datum
from pkg_harvester_localization.gnss_parser import lla_to_enu

SCHEMA = 'autohar.surveyed_boundary.v1'


def validate_ring(points):
    a = np.asarray(points, float)
    if a.ndim != 2 or a.shape[1] != 2 or not 3 <= len(a) <= 10000 or not np.isfinite(a).all():
        raise ValueError('invalid surveyed boundary coordinates')
    if np.linalg.norm(a[0]-a[-1]) < 1e-8:
        a = a[:-1]
    # Use the installed geometry library for nonadjacent crossings, overlaps and degeneracy.
    lib = C.CDLL(ctypes.util.find_library('geos_c'))
    lib.GEOS_init_r.restype = C.c_void_p
    lib.GEOSWKTReader_create_r.argtypes = [C.c_void_p]
    lib.GEOSWKTReader_create_r.restype = C.c_void_p
    lib.GEOSWKTReader_read_r.argtypes = [C.c_void_p, C.c_void_p, C.c_char_p]
    lib.GEOSWKTReader_read_r.restype = C.c_void_p
    lib.GEOSisValid_r.argtypes = [C.c_void_p, C.c_void_p]
    lib.GEOSisValid_r.restype = C.c_char
    lib.GEOSArea_r.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_double)]
    lib.GEOSGeom_destroy_r.argtypes = [C.c_void_p, C.c_void_p]
    lib.GEOSWKTReader_destroy_r.argtypes = [C.c_void_p, C.c_void_p]
    lib.GEOS_finish_r.argtypes = [C.c_void_p]
    ctx = lib.GEOS_init_r()
    reader = lib.GEOSWKTReader_create_r(ctx)
    geom = None
    try:
        wkt = 'POLYGON (('+','.join(f'{x:.12f} {y:.12f}' for x, y in [*a, a[0]])+'))'
        geom = lib.GEOSWKTReader_read_r(ctx, reader, wkt.encode())
        area = C.c_double()
        if not geom or lib.GEOSisValid_r(ctx, geom) != b'\x01' or not lib.GEOSArea_r(ctx, geom, C.byref(area)) or area.value <= 0:
            raise ValueError('self-intersecting or degenerate surveyed boundary')
        return a, area.value
    finally:
        if geom: lib.GEOSGeom_destroy_r(ctx, geom)
        lib.GEOSWKTReader_destroy_r(ctx, reader)
        lib.GEOS_finish_r(ctx)


def transform_xy(points, source, target):
    lib = C.CDLL(ctypes.util.find_library('proj'))
    lib.proj_context_create.restype = C.c_void_p
    lib.proj_context_destroy.argtypes = [C.c_void_p]
    lib.proj_context_set_enable_network.argtypes = [C.c_void_p, C.c_int]
    lib.proj_create_crs_to_crs.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_void_p]
    lib.proj_create_crs_to_crs.restype = C.c_void_p
    lib.proj_normalize_for_visualization.argtypes = [C.c_void_p, C.c_void_p]
    lib.proj_normalize_for_visualization.restype = C.c_void_p
    lib.proj_destroy.argtypes = [C.c_void_p]
    P, Z = C.POINTER(C.c_double), C.c_size_t
    lib.proj_trans_generic.argtypes = [C.c_void_p, C.c_int, P, Z, Z, P, Z, Z, P, Z, Z, P, Z, Z]
    lib.proj_trans_generic.restype = Z
    lib.proj_errno.argtypes = [C.c_void_p]
    lib.proj_errno.restype = C.c_int
    ctx = lib.proj_context_create()
    lib.proj_context_set_enable_network(ctx, 0)
    raw = tr = None
    try:
        raw = lib.proj_create_crs_to_crs(ctx, source.encode(), target.encode(), None)
        if not raw: raise ValueError('unsupported coordinate reference system')
        tr = lib.proj_normalize_for_visualization(ctx, raw)
        if not tr: raise ValueError('coordinate axis normalization failed')
        a = np.asarray(points, float)
        x, y = np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])
        n = lib.proj_trans_generic(tr, 1, x.ctypes.data_as(P), 8, len(x),
                                  y.ctypes.data_as(P), 8, len(y), None, 0, 0, None, 0, 0)
        result = np.column_stack((x, y))
        if n != len(x) or lib.proj_errno(tr) or not np.isfinite(result).all():
            raise ValueError('coordinate conversion failed')
        return result
    finally:
        if tr: lib.proj_destroy(tr)
        if raw: lib.proj_destroy(raw)
        lib.proj_context_destroy(ctx)


def import_landstar(path, source_crs):
    data = Path(path).read_bytes()
    points, ids = [], []
    for row in csv.reader(io.StringIO(data.decode('utf-8-sig'))):
        if not row or not any(row): continue
        if len(row) != 5: raise ValueError('expected LandStar name,code,easting,northing,height')
        if row[0].strip().lower().startswith('base_'): continue
        if row[1].strip().lower() != 'line':
            raise ValueError('boundary row is not explicitly marked line: '+row[0])
        points.append([float(row[2]), float(row[3])])
        ids.append(row[0].strip())
    ring, area = validate_ring(points)
    lonlat = transform_xy(ring, source_crs, 'EPSG:4326')
    validate_ring(lonlat)
    identity = hashlib.sha256(data+source_crs.encode()).hexdigest()
    return dict(schema=SCHEMA, id=identity, source_file=Path(path).name,
                source_sha256=hashlib.sha256(data).hexdigest(), source_software='LandStar / 测地通',
                datum='CGCS2000', boundary_reference='inner_bank_edge', source_crs=source_crs,
                projection_confirmed=False, alignment_confirmed=False, alignment_evidence='',
                point_ids=ids, ring_xy=ring.tolist(), ring_lonlat=lonlat.tolist(),
                area_m2=area, closing_gap_m=float(np.linalg.norm(ring[0]-ring[-1])),
                progress_policy='inside_unharvested_executed_passage_only')


class SurveyedBoundary:
    def __init__(self, path):
        self.path = str(Path(path).resolve())
        self.doc = json.loads(Path(path).read_text())
        d = self.doc
        if (d.get('schema') != SCHEMA or d.get('datum') != 'CGCS2000'
                or d.get('boundary_reference') != 'inner_bank_edge'
                or d.get('progress_policy') != 'inside_unharvested_executed_passage_only'):
            raise ValueError('invalid surveyed boundary contract')
        self.lonlat, _ = validate_ring(d['ring_lonlat'])
        if np.any(np.abs(self.lonlat) > [180., 90.]):
            raise ValueError('invalid surveyed longitude/latitude')
        self.field_id = str(d['id'])
        if not self.field_id: raise ValueError('missing surveyed field identity')
        self.confirmed = (d.get('projection_confirmed') is True and d.get('alignment_confirmed') is True
                          and bool(str(d.get('alignment_evidence', '')).strip()))
        # The checkpoint identity includes the actual coordinates, not just a caller supplied name.
        self.identity = hashlib.sha256(json.dumps([self.field_id, self.lonlat.tolist()],
                                                 separators=(',', ':')).encode()).hexdigest()

    def local_ring(self, origin):
        origin = datum(origin)
        # Survey height has an unconfirmed vertical datum. Use the navigation datum height
        # for the horizontal boundary; never turn field point elevations into vehicle height.
        ring = np.array([lla_to_enu(lat, lon, origin[2], origin)[:2] for lon, lat in self.lonlat])
        if np.max(np.linalg.norm(ring, axis=1)) > 10000.:
            raise ValueError('surveyed boundary is over 10 km from navigation origin')
        return validate_ring(ring)[0]

    def status(self):
        return dict(source='surveyed_boundary', id=self.field_id,
                    source_software=self.doc.get('source_software'), datum=self.doc['datum'],
                    source_crs=self.doc.get('source_crs'), alignment_confirmed=self.confirmed,
                    file=self.path, progress_policy=self.doc['progress_policy'],
                    safety_source='live_semantic_obstacle_overlay')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('--source-crs', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args(argv)
    from .storage import configure_environment, output_path
    configure_environment()
    out = output_path(args.output, directory=False)
    doc = import_landstar(args.source, args.source_crs)
    # Import never authorizes driving, including when a plausible EPSG code was supplied.
    with out.open('x') as stream:
        json.dump(doc, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(out), area_m2=doc['area_m2'],
                          alignment_confirmed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
