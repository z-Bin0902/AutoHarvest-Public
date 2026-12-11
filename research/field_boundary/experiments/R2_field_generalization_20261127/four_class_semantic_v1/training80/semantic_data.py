"""Working-resolution tensors from the released four-class dataset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np
import torch

from files import ROOT, OUT, manifest

TEMPORAL = {'two_frame', 'pose_temporal'}
SPARSE = {'early', 'spatial'} | TEMPORAL

def lidar_image(raw_dir, sid):
    cache = OUT / 'lidar_raster'
    cache.mkdir(exist_ok=True)
    path = cache / (sid + '.npy')
    if path.exists():
        return np.load(path, allow_pickle=False)
    with np.load(raw_dir / 'fusion.npz', allow_pickle=False) as raw:
        uv = raw['uv'].astype(np.float64)
        depth = raw['depth_m'].astype(np.float32).reshape(-1)
        z = raw['xyz'][:, 2].astype(np.float32)
        intensity = raw['intensity'].astype(np.float32).reshape(-1)
        source = raw['source_index'].reshape(-1)
    xy = np.floor((uv + 0.5) * [416 / 1624, 318 / 1240]).astype(np.int64)
    xy[:, 1] += 1
    keep = np.flatnonzero((xy[:, 0] >= 0) & (xy[:, 0] < 416) &
                          (xy[:, 1] >= 1) & (xy[:, 1] < 319) & (depth > 0) &
                          np.isfinite(depth) & np.isfinite(z) & np.isfinite(intensity))
    flat = xy[keep, 1] * 416 + xy[keep, 0]
    order = np.lexsort((source[keep], depth[keep], flat))
    cells = flat[order]
    first = np.r_[True, cells[1:] != cells[:-1]]
    pick = keep[order[first]]
    result = np.zeros((320 * 416, 3), np.float16)
    result[cells[first]] = np.column_stack((
        np.clip(depth[pick] / 50., 0., 1.),
        (np.clip(z[pick], -5., 5.) + 5.) / 10.,
        np.clip(np.log1p(np.maximum(intensity[pick], 0.)) / np.log(257.), 0., 1.)))
    result = result.reshape(320, 416, 3)
    assert len(pick) > 0 and np.all(result[xy[pick, 1], xy[pick, 0], 0] > 0)
    tmp = path.with_name(path.stem + '.' + str(os.getpid()) + '.tmp.npy')
    np.save(tmp, result, allow_pickle=False)
    os.replace(tmp, path)
    return result

class Frames:
    def __init__(self, role, method, protocol, lock):
        self.rows = manifest(role, protocol, lock)
        self.method = method
        self.size = len(self.rows)
        cache = (ROOT / protocol['data']['working_cache_root']).resolve()
        source = (ROOT / protocol['data']['sample_root']).resolve()
        def read_one(row):
            keys = ['sem']
            if method != 'lidar_projected':
                keys.append('rgb')
            if method in SPARSE:
                keys.extend(('point', 'point_to_patch', 'patch_to_point'))
            if method in TEMPORAL:
                keys.append('prev')
            if method == 'pose_temporal':
                keys.extend(('confidence', 'motion'))
            with np.load(cache / row['cache_file'], allow_pickle=False) as pack:
                fields = {k: pack[k] for k in keys}
            if method == 'lidar_projected':
                fields['rgb'] = lidar_image(source / row['frame_dir'], row['sample_id'])
            if method in TEMPORAL:
                usable = row['temporal_usable']
                if method == 'two_frame':
                    fields['confidence'] = np.full(520, float(usable), np.float32)
                    fields['motion'] = np.zeros((520, 2), np.float32)
                elif not usable:
                    assert not np.any(fields['confidence'])
            return fields

        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(read_one, self.rows))
        self.tensors = {}
        self.length = None
        if method in SPARSE:
            self.length = np.array([len(x['point']) for x in records])
        for key in tuple(records[0]):
            if key in ('point', 'point_to_patch'):
                fill = -1 if key == 'point_to_patch' else 0
                array = np.full((self.size, self.length.max()) + records[0][key].shape[1:],
                                fill, records[0][key].dtype)
                for i, r in enumerate(records):
                    array[i, :self.length[i]] = r.pop(key)
            else:
                array = np.stack([r.pop(key) for r in records])
            if key == 'sem':
                self.labels = array
            self.tensors[key] = torch.from_numpy(array).cuda()
        # Geometry and label validity are checked once against the frozen manifests.
        assert self.labels.shape == (self.size, 320, 416)
        counts = np.array([np.bincount(y.ravel(), minlength=256) for y in self.labels])
        assert not counts[:, 4:255].any() and np.all(counts[:, :4].sum(1) > 0)
        self.counts = counts[:, :4].copy()
        if role in ('train', 'validation'):
            expected = lock['splits'][role]['working_resolution_label_counts']['pixels_by_id']
            assert counts[:, [0, 1, 2, 3, 255]].sum(0).tolist() == expected
        self.class_mass = self.counts @ np.array(protocol['objective']['class_weights'], np.float32).astype(np.float64)

    def batch(self, indices, augmentation=None):
        rows = torch.from_numpy(np.asarray(indices, dtype=np.int64)).cuda()
        max_points = int(self.length[indices].max()) if self.length is not None else 0
        batch = {}
        for key, tensor in self.tensors.items():
            if key in ('point', 'point_to_patch'):
                tensor = tensor[:, :max_points]
            batch[key] = tensor.index_select(0, rows)
        if self.method == 'lidar_projected':
            batch['rgb'] = batch['rgb'].float()
            return batch
        params = None if augmentation is None else torch.from_numpy(augmentation[indices]).cuda()
        for key in ('rgb', 'prev'):
            if key not in batch:
                continue
            image = batch[key].float().div_(255.)
            if params is not None:
                content = image[:, 1:319]
                content.sub_(0.5).mul_(params[:, 0, None, None, None]).add_(0.5)
                content.add_(params[:, 1, None, None, None]).clamp_(0., 1.)
            batch[key] = image
        if params is not None and 'point' in batch:
            # Point RGB is stored in [-1,1]. Apply exactly the image color transform.
            color = batch['point'][..., :3].float()
            color.mul_(params[:, 0, None, None]).add_(2 * params[:, 1, None, None]).clamp_(-1., 1.)
            batch['point'][..., :3] = color.to(batch['point'].dtype)
        return batch
