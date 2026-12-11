"""Vehicle self-mask and evidence-based historical/current harvest maps.

Semantic land use is separate from occupancy: crop is a work area, not an
obstacle. No geometry-only road/crop recognizer or vehicle control is implied.
"""
import json
import os
from pathlib import Path
import numpy as np
import yaml
from . import gnss_installation

UNKNOWN, ROAD, CROP, OBSTACLE = 0, 1, 2, 3
LABELS = {'unknown': UNKNOWN, 'road': ROAD, 'crop': CROP, 'obstacle': OBSTACLE}


def load_config(path, installation=None):
    config = yaml.safe_load(Path(path).read_text())
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported harvest map configuration')
    for key in ['voxel_m', 'map_cell_m', 'sample_period_s', 'stale_after_s', 'ray_max_range_m']:
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(key + ' must be finite and positive')
    for key in ['max_voxels', 'max_grid_cells', 'clear_confirmations', 'ray_budget', 'max_points_per_scan']:
        if int(config[key]) != config[key] or config[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    if config['self_filter']['frame'] != 'lidar_origin_vehicle_flu':
        raise ValueError('Self-mask must be relative to the LiDAR origin in vehicle FLU axes')
    for box in config['self_filter']['boxes']:
        lo, hi = np.asarray(box['min_m']), np.asarray(box['max_m'])
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
            raise ValueError('Every self-mask box needs finite min < max bounds')
    for key in ['annotations', 'baseline_seed']:
        if config.get(key):
            value = Path(config[key]).expanduser()
            config[key] = str((Path(path).parent/value).resolve() if not value.is_absolute() else value)
    if config.get('annotations'):
        annotation_path = Path(config['annotations']).expanduser()
        config['annotations'] = str((Path(path).parent/annotation_path).resolve() if not annotation_path.is_absolute() else annotation_path)
    return gnss_installation.resolve(config, os.environ.get(gnss_installation.ENV) or installation)


def mount_rotation(config):
    angle = np.deg2rad(config['mount_pitch_deg'])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def self_mask(xyz, config, preview=False):
    result = np.zeros(len(xyz), dtype=bool)
    if not preview and not config['self_filter']['enabled']:
        return result
    upright = np.asarray(xyz) @ mount_rotation(config).T
    for box in config['self_filter']['boxes']:
        result |= ((upright >= box['min_m']) & (upright <= box['max_m'])).all(axis=1)
    return result


def inside_polygon(xy, polygon):
    polygon = np.asarray(polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError('Annotation polygon needs at least 3 finite XY vertices')
    result = np.zeros(len(xy), dtype=bool)
    x, y = xy[:, 0], xy[:, 1]
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[1] == b[1]:
            continue
        result ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
    return result


class Annotations:
    def __init__(self, config, data=None):
        if data is None and config.get('annotations'):
            data = json.loads(Path(config['annotations']).read_text())
        self.data = data or {'schema_version': 1, 'frame_id': config['frame_id'],
                            'geodetic_origin': config['geodetic_origin'], 'regions': [], 'harvest_events': []}
        if self.data.get('schema_version') != 1 or self.data['frame_id'] != config['frame_id']:
            raise ValueError('Annotation coordinate frame mismatch')
        if not np.allclose(self.data['geodetic_origin'], config['geodetic_origin'], atol=1e-9, rtol=0):
            raise ValueError('Annotation ENU origin mismatch; coordinates must be transformed first')
        for region in self.data['regions']:
            if region['label'] not in LABELS:
                raise ValueError('Unknown semantic label')
            inside_polygon(np.empty((0, 2)), region['polygon'])
        for event in self.data.get('harvest_events', []):
            if not np.isfinite(event['from_time_s']) or event['from_time_s'] < 0:
                raise ValueError('Harvest confirmation needs a nonnegative session-relative time')
            inside_polygon(np.empty((0, 2)), event['polygon'])

    def classify(self, xyz):
        labels = np.zeros(len(xyz), dtype=np.uint8)
        # Explicit obstacle annotations override land-use polygons regardless of order.
        for region in sorted(self.data['regions'], key=lambda r: r['label'] == 'obstacle'):
            labels[inside_polygon(xyz[:, :2], region['polygon'])] = LABELS[region['label']]
        return labels

    def harvested(self, xy, time_s):
        result = np.zeros(len(xy), dtype=bool)
        for event in self.data.get('harvest_events', []):
            if time_s >= event['from_time_s']:
                result |= inside_polygon(xy, event['polygon'])
        return result


class HarvestMap:
    def __init__(self, config, annotations=None):
        self.config = config
        self.annotations = annotations or Annotations(config)
        self.resolution = config['voxel_m']
        self.history, self.baseline, self.current = {}, {}, {}
        self.first_cells, self.clear_votes, self.cleared = {}, {}, {}
        self.time = -np.inf
        self.stats = {'scans': 0, 'input_points': 0, 'self_removed_points': 0, 'cleared_voxels': 0}
        self.baseline_frozen = False
        if config.get('baseline_seed'):
            seed = Path(config['baseline_seed'])
            old = yaml.safe_load((seed.parent/'config_snapshot.yaml').read_text())
            if old['frame_id'] != config['frame_id'] or not np.allclose(old['geodetic_origin'], config['geodetic_origin'], atol=1e-9, rtol=0):
                raise ValueError('Frozen reference map coordinate system mismatch')
            with np.load(seed) as data:
                points = data['xyzi'].copy()
            if not np.isfinite(points).all() or len(points) > config['max_voxels']:
                raise ValueError('Invalid or oversized frozen reference map')
            for point in points:
                key = tuple(np.floor(point[:3]/self.resolution).astype(np.int64))
                self.baseline.setdefault(key, (point.copy(), -1.))
            self.baseline_frozen = True

    def observe(self, xyzi, origins, time_s):
        """Input already self-filtered, georeferenced points and per-point ray origins.

        Absence/age never means free. At most one clear vote per voxel per scan;
        current hits override frees, endpoints and two voxel widths are excluded.
        """
        if not np.isfinite(time_s) or time_s <= self.time:
            raise ValueError('Map time must increase; replay rewind requires a fresh map')
        self.time = float(time_s)
        xyzi = np.asarray(xyzi, dtype=np.float32)
        origins = np.asarray(origins, dtype=float)
        if xyzi.shape != (len(xyzi), 4) or origins.shape != (len(xyzi), 3):
            raise ValueError('Expected XYZI points and a matching XYZ ray origin per point')
        if not np.isfinite(xyzi).all() or not np.isfinite(origins).all():
            raise ValueError('Non-finite map points or ray origins')
        self.stats['scans'] += 1
        self.stats['input_points'] += len(xyzi)
        if not len(xyzi):
            return
        keys, inverse = np.unique(np.floor(xyzi[:, :3]/self.resolution).astype(np.int64), axis=0, return_inverse=True)
        count = np.bincount(inverse)
        means = np.column_stack([np.bincount(inverse, weights=xyzi[:, i])/count for i in range(4)]).astype(np.float32)
        key_list = [tuple(k) for k in keys]
        new_keys = sum(k not in self.history for k in key_list)
        if len(self.history)+new_keys > self.config['max_voxels']:
            raise RuntimeError('Map voxel limit reached; save and start another segment')
        hits = set(key_list)
        # Dense samples along real measured rays; sampling may miss cells but never
        # extends beyond a measured return. Multiple frames are required to clear.
        ids = np.linspace(0, len(xyzi)-1, min(len(xyzi), self.config['ray_budget']), dtype=int)
        vectors = xyzi[ids, :3]-origins[ids]
        lengths = np.linalg.norm(vectors, axis=1)
        step = self.resolution*.5
        stop = np.minimum(lengths-2*self.resolution, self.config['ray_max_range_m'])
        distances = np.arange(step, max(step, float(stop.max())), step)
        if len(distances):
            valid = distances[None, :] < stop[:, None]
            samples = origins[ids, None, :] + vectors[:, None, :]/np.maximum(lengths[:, None, None], 1e-12)*distances[None, :, None]
            free_keys = np.unique(np.floor(samples[valid]/self.resolution).astype(np.int64), axis=0)
            for key in map(tuple, free_keys):
                if key in self.current and key not in hits:
                    votes = self.clear_votes.get(key, 0)+1
                    self.clear_votes[key] = votes
                    if votes >= self.config['clear_confirmations']:
                        self.cleared[key] = self.time
                        del self.current[key]
                        del self.clear_votes[key]
                        self.stats['cleared_voxels'] += 1
        before = self.config.get('baseline_before_s')
        for key, point in zip(key_list, means):
            self.history.setdefault(key, (point.copy(), self.time))
            cell = tuple(np.floor(point[:2]/self.config['map_cell_m']).astype(np.int64))
            first = self.first_cells.setdefault(cell, self.time)
            if not self.baseline_frozen and (before is None or self.time <= before) and self.time-first <= self.config['baseline_capture_window_s']:
                self.baseline.setdefault(key, (point.copy(), self.time))
            self.current[key] = (point.copy(), self.time)
            self.clear_votes.pop(key, None)
            self.cleared.pop(key, None)

    def arrays(self, layer, at_time=None):
        now = self.time if at_time is None else float(at_time)
        records = getattr(self, layer)
        points = np.array([v[0] for v in records.values()], dtype=np.float32).reshape(-1, 4)
        times = np.array([v[1] for v in records.values()], dtype=np.float64)
        return {'xyzi': points, 'observed_s': times, 'semantic': self.annotations.classify(points),
                'stale': (now-times > self.config['stale_after_s']) if layer == 'current' else np.zeros(len(points), dtype=bool)}

    def grid(self, at_time=None):
        """Work-zone permissions, NOT a certified obstacle/collision costmap."""
        now = self.time if at_time is None else float(at_time)
        a = self.arrays('current', at_time=now)
        cell_size = self.config['map_cell_m']
        if not len(a['xyzi']):
            return {'cell_xy': np.empty((0, 2), dtype=np.int64), 'semantic': np.empty(0, dtype=np.uint8),
                    'work_permission': np.empty(0, dtype=np.int8), 'observed_s': np.empty(0),
                    'harvest_confirmed': np.empty(0, dtype=bool)}
        cells, inv = np.unique(np.floor(a['xyzi'][:, :2]/cell_size).astype(np.int64), axis=0, return_inverse=True)
        labels = np.zeros(len(cells), dtype=np.uint8)
        # Priority: unknown < road < crop < obstacle; obstacle always wins.
        np.maximum.at(labels, inv, a['semantic'])
        last = np.full(len(cells), -np.inf)
        np.maximum.at(last, inv, a['observed_s'])
        permission = np.full(len(cells), -1, dtype=np.int8)
        permission[np.isin(labels, [ROAD, CROP])] = 0
        permission[labels == OBSTACLE] = 100
        permission[now-last > self.config['stale_after_s']] = -1
        harvested = self.annotations.harvested((cells+.5)*cell_size, now) & (labels == CROP)
        return {'cell_xy': cells, 'semantic': labels, 'work_permission': permission,
                'observed_s': last, 'harvest_confirmed': harvested}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for layer in ['history', 'baseline', 'current']:
            a = self.arrays(layer)
            tmp = directory/(layer+'.writing.npz')
            np.savez_compressed(tmp, **a)
            tmp.replace(directory/(layer+'.npz'))
            write_pcd(directory/(layer+'.pcd'), a['xyzi'])
        np.savez_compressed(directory/'work_state.npz', **self.grid())
        np.savez_compressed(directory/'cleared_evidence.npz', voxel_keys=np.array(list(self.cleared), dtype=np.int64).reshape(-1, 3),
                            cleared_s=np.array(list(self.cleared.values())))
        (directory/'config_snapshot.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False))
        (directory/'annotations_snapshot.json').write_text(json.dumps(self.annotations.data, indent=2))
        report = dict(self.stats, time_s=self.time, history_points=len(self.history), baseline_points=len(self.baseline),
                      current_points=len(self.current), voxel_m=self.resolution, frame_id=self.config['frame_id'],
                      geodetic_origin=self.config['geodetic_origin'], self_filter_enabled=self.config['self_filter']['enabled'],
                      semantic_source='manual land-use polygons; unlabelled remains unknown',
                      baseline_kind=('frozen supplied reference; its acquisition coverage and quality still apply' if self.baseline_frozen else 'first-observed cells within capture window and optional time cutoff; not guaranteed pre-harvest'),
                      baseline_prior_session_time_sentinel=-1,
                      current_kind='latest occupied observations; only repeated measured free-ray evidence clears',
                      work_permission_is_collision_costmap=False, independent_accuracy_validated=False,
                      automatic_harvest_confirmation=False, timestamp_units='seconds since session start')
        (directory/'result.json').write_text(json.dumps(report, indent=2))
        return report


class CameraColorMap(HarvestMap):
    """Global map of camera-visible, measured XYZ/RGB pairs with source records.

    Caller projects and visibility-filters points before insertion. Existing
    free-ray clearing is reused; uncolored observations cannot enter this map.
    """
    SOURCE_FIELDS = ('camera_index', 'cloud_index', 'point_index', 'point_time_ns',
                     'camera_stamp_ns', 'lidar_stamp_ns', 'u', 'v')

    def __init__(self, config, annotations=None):
        if config.get('baseline_seed'):
            raise ValueError('CameraColorMap needs a fresh map, not an uncolored baseline')
        super().__init__(config, annotations)
        self.color_records = {layer: {} for layer in ('history', 'baseline', 'current')}

    def observe(self, xyzi, origins, time_s, rgb, sources):
        xyzi = np.asarray(xyzi, dtype=np.float32)
        rgb = np.asarray(rgb)
        sources = np.asarray(sources)
        if rgb.shape != (len(xyzi), 3) or rgb.dtype != np.uint8:
            raise ValueError('One uint8 RGB observation is required for every map input point')
        if sources.shape != (len(xyzi),) or not all(k in (sources.dtype.names or ()) for k in self.SOURCE_FIELDS):
            raise ValueError('Every colored point needs camera/LiDAR/pixel source information')
        if len(sources) and (np.any(sources['u'] >= 1624) or np.any(sources['v'] >= 1240) or
                             np.any(sources['u'] < 0) or np.any(sources['v'] < 0)):
            raise ValueError('Color source pixel outside the verified camera dimensions')
        super().observe(xyzi, origins, time_s)
        if not len(xyzi):
            return
        voxel = np.floor(xyzi[:, :3]/self.resolution).astype(np.int64)
        keys, inverse = np.unique(voxel, axis=0, return_inverse=True)
        distance = np.sum((xyzi[:, :3]-(voxel+.5)*self.resolution)**2, axis=1)
        gray = rgb @ np.array([.299, .587, .114])
        weak = ((gray < 16) | (rgb.max(axis=1) >= 250)).astype(np.uint8)
        order = np.lexsort((np.arange(len(xyzi)), distance, weak, inverse))
        chosen = order[np.r_[True, inverse[order][1:] != inverse[order][:-1]]]
        for i in chosen:
            key = tuple(voxel[i]);record = (rgb[i].copy(), sources[i].copy())
            for layer in ('history', 'baseline', 'current'):
                records = getattr(self, layer)
                if key in records and records[key][1] == self.time:
                    records[key] = (xyzi[i].copy(), self.time)
                    self.color_records[layer][key] = record

    def arrays(self, layer, at_time=None):
        result = super().arrays(layer, at_time)
        records = [self.color_records[layer][key] for key in getattr(self, layer)]
        result['rgb'] = np.asarray([r[0] for r in records], dtype=np.uint8).reshape(-1, 3)
        result['rgb_valid'] = np.ones(len(records), dtype=bool)
        for name in self.SOURCE_FIELDS:
            result[name] = np.asarray([r[1][name] for r in records], dtype=np.int64)
        return result

    def save(self, directory):
        report = super().save(directory)
        directory = Path(directory)
        for layer in ('history', 'baseline', 'current'):
            arrays = self.arrays(layer)
            write_colored_pcd(directory/(layer+'.pcd'), arrays['xyzi'], arrays['rgb'])
        report.update(camera_fov_only=True, all_points_have_rgb=True,
                      geometry_representative='actual measured point paired with its exact observed pixel RGB')
        (directory/'result.json').write_text(json.dumps(report, indent=2))
        return report


def write_colored_pcd(path, xyzi, rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.shape != (len(xyzi), 3):
        raise ValueError('RGB must match every exported point')
    packed = ((rgb[:, 0].astype(np.uint32) << 16) |
              (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32))
    values = np.column_stack((xyzi, packed.view(np.float32))).astype('<f4')
    header = (f'VERSION 0.7\nFIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\nTYPE F F F F F\n'
              f'COUNT 1 1 1 1 1\nWIDTH {len(values)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {len(values)}\nDATA binary\n')
    temporary = Path(str(path)+'.writing')
    with temporary.open('wb') as stream:
        stream.write(header.encode());stream.write(values.tobytes())
    temporary.replace(path)


def write_pcd(path, xyzi):
    header = f'VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(xyzi)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyzi)}\nDATA binary\n'
    temporary = Path(str(path)+'.writing')
    with temporary.open('wb') as stream:
        stream.write(header.encode()); stream.write(np.asarray(xyzi, dtype='<f4').tobytes())
    temporary.replace(path)
