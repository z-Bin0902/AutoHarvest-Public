"""Read-only adapter for hash-bound, validation-only frozen-model predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
from semantic_core import Observation


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def cached_observation(frame, segment, model, model_id, path, a, *, image_shape=(1240, 1624)):
    """No projection, rescaling or deskew here: upstream saved world points are final."""
    source = frame['association']
    if frame['split'] != 'val' or frame['component_id'] != segment['component_id']:
        raise ValueError('Input is not on the frozen validation allowlist')
    if int(a['camera_stamp_ns']) != source['camera_stamp_ns'] or int(a['lidar_stamp_ns']) != source['lidar_stamp_ns']:
        raise ValueError('Source timestamp mismatch')
    if len(a['world_xyzi']) != len(a[model+'_probability']):
        raise ValueError('Prediction is not in source point order')
    ids = a['map_ids']
    if not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid map selection indices')
    if np.any(ids < 0) or np.any(ids >= len(a['world_xyzi'])):
        raise ValueError('Map point index out of range')
    uv = a['pixel'][ids]
    valid = (a['visible'][ids] & (a['reason'][ids] == 0) & (uv[:, 0] >= 0)
             & (uv[:, 0] < image_shape[1]) & (uv[:, 1] >= 0)
             & (uv[:, 1] < min(frame['roi_bottom'], image_shape[0])))
    if not valid.all():
        raise ValueError('Cached map selection violates original visibility/ROI')
    selected = a[model+'_probability'][ids]
    if not np.array_equal(selected.argmax(1), a[model+'_semantic'][ids]):
        raise ValueError('Saved semantic codes disagree with four-class probabilities')
    session = source['source_session']
    stamp = source['camera_stamp_ns']
    return Observation(packet_id=f"{session}/{stamp}/{source['lidar_stamp_ns']}",
                       timestamp_ns=stamp, session=session, model_id=model_id,
                       frame_id=segment['frame_id'], origin=tuple(segment['origin']),
                       pose_chain=segment['chain_id'], xyz=a['world_xyzi'][ids, :3],
                       probability=selected, pixels=uv, valid=valid,
                       point_index=a['source_point_index'][ids], point_time_ns=a['point_time_ns'][ids],
                       source=dict(source, sample_id=frame['sample_id'], frame_file=str(path),
                                   roi_bottom=frame['roi_bottom'], model_id=model_id))


def export_arrays(core, template, timestamp_ns, start_ns):
    from semantic_core import UNKNOWN, UNCERTAIN, CONFLICT, PENDING
    keys = template['voxel_key']
    rows = [core.state(k, timestamp_ns) for k in keys]
    # These geometry arrays are copied byte-for-byte from the original map layer.
    out = {k: template[k].copy() for k in ['voxel_key', 'xyzi', 'rgb', 'rgb_valid']}
    types = dict(semantic=np.uint16, confidence=np.float32, flags=np.uint16,
                 observation_count=np.uint32, latest_candidate=np.uint16,
                 first_ns=np.int64, last_ns=np.int64, last_valid_ns=np.int64,
                 age_s=np.float64, recent_count=np.uint16, pending_count=np.uint16,
                 switches=np.uint32, resets=np.uint32, conflict_score=np.float32)
    for k, dtype in types.items(): out[k] = np.asarray([r[k] for r in rows], dtype=dtype)
    for k in ['probability', 'latest_probability', 'fused_probability']:
        out[k] = np.asarray([r[k] for r in rows], np.float32).reshape(-1, 4)
    for name in ['first', 'last']:
        out[name+'_observed_s'] = np.where(out[name+'_ns'] >= 0, (out[name+'_ns']-start_ns) / 1e9, -1.)
    out['harvest_confirmed'] = np.zeros(len(keys), bool)
    # This is the original RGB geometry layer's ray-clear evidence, not a class.
    out['rgb_geometry_clear_evidence'] = (template['flags'] & 8) != 0
    out['semantic_usable'] = ((out['semantic'] != UNKNOWN)
                              & ((out['flags'] & (UNCERTAIN | CONFLICT | PENDING)) == 0))
    # No flags encode driving permission. Age is informational, never a semantic deletion.
    for which in ['latest_source', 'stable_source']:
        for field in ['camera_stamp_ns', 'lidar_stamp_ns', 'point_index', 'point_time_ns', 'u', 'v']:
            out[which+'_'+field] = np.asarray([r[which].get(field, -1) for r in rows], np.int64)
    out['query_timestamp_ns'] = np.int64(timestamp_ns)
    return out


def array_digest(arrays, keys=None):
    h = hashlib.sha256()
    for key in sorted(keys or arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def counts(a):
    from semantic_core import UNKNOWN, UNCERTAIN, CONFLICT, PENDING, AGED
    return dict(voxels=len(a['semantic']), stored_class_voxels=[int((a['semantic']==i).sum()) for i in range(4)],
                unknown_voxels=int((a['semantic']==UNKNOWN).sum()),
                usable_class_voxels=[int(((a['semantic']==i)&a['semantic_usable']).sum()) for i in range(4)],
                conflict_voxels=int(((a['flags']&CONFLICT)!=0).sum()),
                pending_voxels=int(((a['flags']&PENDING)!=0).sum()),
                uncertain_voxels=int(((a['flags']&UNCERTAIN)!=0).sum()),
                aged_voxels=int(((a['flags']&AGED)!=0).sum()),
                rgb_geometry_cleared_voxels=int(a['rgb_geometry_clear_evidence'].sum()),
                cleared_with_retained_class=int((a['rgb_geometry_clear_evidence']&(a['semantic']!=UNKNOWN)).sum()),
                multi_observation_voxels=int((a['observation_count']>=2).sum()),
                stored_known_fraction=float((a['semantic']!=UNKNOWN).mean()),
                usable_fraction=float(a['semantic_usable'].mean()),
                observed_xy_footprint_m2=float(len(np.unique(a['voxel_key'][a['observation_count']>0,:2],axis=0))*.25**2),
                footprint_is_not_field_coverage=True, harvest_confirmed=0)
