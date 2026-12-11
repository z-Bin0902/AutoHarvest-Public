"""Four-arm CPU comparison of an explicitly supplied, genuine probability cache.

This does NOT extract a video or run SegFormer. A cache producer must preserve
all four model softmax channels on the original RGB grid. See README for schema.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .continuity import (Settings, UNKNOWN, alignment, estimate_flow, labels,
                        pair_metrics, probabilities, rgb_image, spatial,
                        temporal, warp_history)

NAMES = ['unharvested_rice', 'road', 'harvested_area', 'other']
ARMS = ['raw', 'spatial', 'temporal', 'combined']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_path(root, entry, name='file'):
    path = (root / entry[name]).resolve()
    if sha256(path) != entry['sha256']:
        raise ValueError('input hash mismatch: ' + str(path))
    return path


def scores(matrix):
    support = matrix.sum(axis=1)
    predicted = matrix[:, :4].sum(axis=0)
    true_positive = np.diag(matrix[:, :4])
    union = support + predicted - true_positive
    iou = [float(true_positive[c]/union[c]) if union[c] else None for c in range(4)]
    return {'confusion_4x5': matrix.tolist(), 'iou': iou,
            'mean_iou_nonempty_union': float(np.mean([v for v in iou if v is not None])) if any(v is not None for v in iou) else None,
            'scope': 'human-labelled pixels only; unknown predictions count as misses'}


def run(manifest_path, output, max_gap_s=0.25):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('choose a new output directory')
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError('max gap must be positive and finite')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('classes') != NAMES or manifest.get('unknown_id') != UNKNOWN or
            manifest.get('probability_source') != 'model_softmax'):
        raise ValueError('requires exact taxonomy and genuine model_softmax input')
    if not manifest.get('source_state') or not manifest.get('checkpoint_sha256'):
        raise ValueError('source state and checkpoint provenance are required')
    frames = manifest['frames']
    if not 1 <= len(frames) <= 120:
        raise ValueError('bounded pilot: supply between 1 and 120 frames')
    config, history, rows = Settings(), [], []
    matrices = {arm: np.zeros((4, 5), np.int64) for arm in ARMS}
    annotated = 0
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for index, entry in enumerate(frames):
        stamp, sequence = float(entry['timestamp_s']), entry['sequence_id']
        if not np.isfinite(stamp) or not sequence:
            raise ValueError('finite timestamp and sequence_id required')
        source = checked_path(manifest_path.parent, entry)
        with np.load(source, allow_pickle=False) as data:
            p = probabilities(data['probabilities']).copy()
            rgb = rgb_image(data['rgb'], p.shape[:2]).copy()
        reset = None
        if history:
            previous = history[-1]
            if previous['sequence'] != sequence: reset = 'sequence_changed'
            elif previous['rgb'].shape != rgb.shape: reset = 'size_changed'
            elif stamp <= previous['stamp']: reset = 'timestamp_not_increasing'
            elif stamp-previous['stamp'] > max_gap_s: reset = 'timestamp_gap'
        if reset:
            history = []
        history = [item for item in history if stamp-item['stamp'] <= max_gap_s][-2:]
        start = time.perf_counter()
        ps = spatial(p, rgb, config)
        raw_histories, spatial_histories, mappings = [], [], []
        for item in history:
            backward, forward = estimate_flow(rgb, item['rgb'])
            mapping = alignment(backward, forward, config)
            mappings.append(mapping)
            raw_histories.append(warp_history(item['p'], mapping, config))
            spatial_histories.append(warp_history(item['ps'], mapping, config))
        outputs = {'raw': p, 'spatial': ps,
                   'temporal': temporal(p, raw_histories, config),
                   'combined': temporal(ps, spatial_histories, config)}
        elapsed_ms = (time.perf_counter()-start)*1000
        predictions = {arm: labels(value, config.threshold) for arm, value in outputs.items()}
        # Spatial mixing may alter confidence. Original unknown remains unknown
        # in ALL arms, including the combined arm.
        for prediction in predictions.values():
            prediction[p.max(axis=-1) < config.threshold] = UNKNOWN
        truth = None
        if entry.get('human_mask'):
            mask_path = checked_path(manifest_path.parent, entry['human_mask'])
            truth = np.asarray(Image.open(mask_path), dtype=np.uint16)
            if truth.shape != p.shape[:2] or not np.isin(truth, [0, 1, 2, 3, UNKNOWN]).all():
                raise ValueError('human mask must match original probability grid/taxonomy')
            annotated += 1
        row = {'index': index, 'sequence_id': sequence, 'timestamp_s': stamp,
               'input_sha256': entry['sha256'], 'history_frames': len(history),
               'history_reset': reset, 'all_arms_cpu_fusion_ms': elapsed_ms, 'arms': {}}
        folder = output / ('%04d' % index)
        folder.mkdir()
        for arm, prediction in predictions.items():
            Image.fromarray(prediction).save(folder / (arm + '.png'))
            item = {'class_fraction': [float(np.mean(prediction == c)) for c in range(4)],
                    'unknown_fraction': float(np.mean(prediction == UNKNOWN)),
                    'changed_from_raw_fraction': float(np.mean(prediction != predictions['raw']))}
            if history:
                item['previous_frame'] = pair_metrics(prediction, history[-1]['labels'][arm], mappings[-1])
            if truth is not None:
                known = truth < 4
                encoded = 5*truth[known].astype(np.int64) + np.where(prediction[known] < 4, prediction[known], 4)
                matrix = np.bincount(encoded, minlength=20).reshape(4, 5)
                matrices[arm] += matrix
                item['human_label_scores'] = scores(matrix)
            row['arms'][arm] = item
        rows.append(row)
        # Store original/spatial-only evidence, never temporal fused evidence.
        history.append({'rgb': rgb, 'p': p, 'ps': ps, 'stamp': stamp,
                        'sequence': sequence, 'labels': predictions})
        history = history[-2:]
    result = {'status': 'COMPLETE', 'manifest_sha256': sha256(manifest_path),
              'checkpoint_sha256': manifest['checkpoint_sha256'],
              'source_state': manifest['source_state'], 'settings': asdict(config),
              'window_frames': 3, 'max_gap_s': max_gap_s,
              'includes_model_inference_time': False, 'annotated_frames': annotated,
              'accuracy_established': False,
              'notes': ['Local spatial baseline only, not whole-field region grouping.',
                        'Temporal metrics describe consistency, not correctness.',
                        'Frame count window is nonrecursive; raw/spatial-only histories.',
                        'Flow support is common to all arms; unknown changes count.',
                        'No keyframe acceleration or ROS integration is implemented.'],
              'frames': rows,
              'human_label_scores': {arm: scores(matrices[arm]) for arm in ARMS} if annotated else None}
    (output/'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-gap-s', type=float, default=0.25)
    args = parser.parse_args()
    result = run(args.manifest, args.output, args.max_gap_s)
    print(json.dumps({'status': result['status'], 'frames': len(result['frames']),
                      'annotated_frames': result['annotated_frames']}))
