"""Georeferenced exterior rings. Harvest history belongs exclusively to a named job checkpoint."""
import fcntl
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from autohar_planning_core.field_outline import contains, crossings, distance_to_ring
from pkg_harvester_localization.gnss_parser import enu_to_lla, lla_to_enu


def datum(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all() or abs(point[0]) > 90 or abs(point[1]) > 180:
        raise ValueError('invalid field map GNSS datum')
    return point.tolist()


def reproject(points, old, new):
    return np.array([lla_to_enu(*enu_to_lla(x, y, 0., old), new)[:2] for x, y in points])


class AmbiguousField(ValueError):
    """More than one surveyed field matches the vehicle at the same priority."""


class FieldMaps:
    def __init__(self, directory, entry_reach):
        self.directory = Path(directory)
        self.entry_reach = entry_reach

    def find(self, origin, xy, allow_entry=True):
        """Match the containing field, then a unique surveyed entry; never choose a nearest centroid."""
        location = enu_to_lla(float(xy[0]), float(xy[1]), 0., datum(origin))
        inside, entry = [], []
        for path in sorted(self.directory.glob('*.json')):
            doc = json.loads(path.read_text())
            if doc.get('schema') != 'autohar.field_boundary.v1':
                raise ValueError('invalid field boundary schema: '+path.name)
            ref = datum(doc['origin'])
            pos = np.array(lla_to_enu(*location, ref))
            if abs(pos[2]) > 1000.:
                continue
            ring = np.asarray(doc['ring'], dtype=float)
            gate = np.asarray(doc['entry'], dtype=float)
            if (ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 or gate.shape != (2,) or
                    not np.isfinite(ring).all() or not np.isfinite(gate).all() or doc['id'] != path.stem):
                raise ValueError('invalid field boundary geometry: '+path.name)
            if contains(ring, pos[:2]):
                inside.append(doc)
            elif allow_entry and not contains(ring, gate) and np.linalg.norm(gate-pos[:2]) <= self.entry_reach:
                entry.append(doc)
        matches = inside or entry
        if len(matches) > 1:
            raise AmbiguousField('ambiguous_geographic_field_match')
        if not matches:
            return None
        doc = matches[0]
        pts = reproject([*doc['ring'], doc['entry']], doc['origin'], origin)
        return doc['id'], pts[:-1], pts[-1]

    def register(self, origin, ring, entry):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory/'.registry.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # The interior, rather than the shared entry road, identifies concurrent duplicate surveys.
            ring = np.asarray(ring, dtype=float)
            y = float((ring[:, 1].min()+ring[:, 1].max())/2)
            spans = crossings(ring, y).reshape(-1, 2)
            left, right = spans[np.argmax(spans[:, 1]-spans[:, 0])]
            existing = self.find(origin, ((left+right)/2, y), allow_entry=False)
            if existing is not None:
                old = existing[1]
                if (any(distance_to_ring(old, p) > 1. for p in ring)
                        or any(distance_to_ring(ring, p) > 1. for p in old)):
                    raise ValueError('overlapping_inconsistent_field_boundaries')
                return existing[0]
            field_id = uuid4().hex
            doc = dict(schema='autohar.field_boundary.v1', id=field_id, origin=datum(origin),
                       entry=np.asarray(entry).tolist(), ring=np.asarray(ring).tolist())
            with tempfile.NamedTemporaryFile(mode='w', dir=self.directory, suffix='.tmp', delete=False) as out:
                json.dump(doc, out, allow_nan=False)
                out.flush()
                os.fsync(out.fileno())
            os.replace(out.name, self.directory/(field_id+'.json'))
            return field_id


def resume_reference(path):
    """Keep the original ENU grid aligned when explicitly continuing a field job after restart."""
    if not path or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if 'geodetic_origin' in saved:
            return datum(saved['geodetic_origin']), str(saved['frame'])
    return None
