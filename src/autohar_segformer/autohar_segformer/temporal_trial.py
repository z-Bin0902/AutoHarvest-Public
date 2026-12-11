"""Fixed, bounded three-arm feature-attention experiment; no ROS defaults change.

A is frozen dark300. B and C are equally sized residual adapters with identical
initialization and sample order. Only C receives real causal context. Cached
FP32 base features/logits are immutable; unlabelled context never supplies GT.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import random
import time
import traceback

import numpy as np
from PIL import Image

from .agriculture import NAMES, UNKNOWN, confusion, scores
from .images import ImageGeometry, letterbox, restore_probabilities
from .finetune import prepare_pair

ARMS = ('single_frame_dark300', 'current_frame_adapter', 'temporal_attention_adapter')
SEED, STEPS, BATCH, SIZE = 20260927, 300, 2, 512
MODEL_SHA = 'b77fd3470eb2072714759b3254bd883136cd36c56cc10df52c58aa4e27b4aad4'
SOURCE_SHA = '3ef2e2eca6a79dad67721e5cbbd39356ffc1b04e1c2bb06c7afb2a8eed0501f2'
THRESHOLD = .5


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def progress(out, stage, **kwargs):
    row = dict(status='RUNNING', stage=stage, **kwargs)
    write_json(out / 'progress.json', row)
    print(json.dumps(row), flush=True)


@contextmanager
def gpu_lock(path):
    """Advisory lock shared with the full-video baseline; never delete its inode."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        print(json.dumps({'waiting_for_gpu_lock': str(path)}), flush=True)
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def checked_image(frame):
    path = Path(frame['image'])
    if sha256(path) != frame['image_sha256']:
        raise ValueError('image hash changed: ' + str(path))
    rgb = np.asarray(Image.open(path).convert('RGB'))
    if hashlib.sha256(rgb.tobytes()).hexdigest() != frame['rgb_sha256']:
        raise ValueError('RGB hash changed: ' + str(path))
    if list(rgb.shape[:2]) != frame['shape_hw']:
        raise ValueError('image shape mismatch')
    return rgb


def checked_mask(sample, shape):
    if sha256(sample['mask']) != sample['mask_sha256']:
        raise ValueError('human mask changed: ' + sample['id'])
    truth = np.asarray(Image.open(sample['mask']), dtype=np.uint16)
    if truth.shape != tuple(shape) or not np.isin(truth, [0, 1, 2, 3, UNKNOWN]).all():
        raise ValueError('human mask shape or taxonomy mismatch')
    return truth


def validate_contexts(manifest_path):
    from .temporal_attention import valid_past_frames
    data = json.loads(manifest_path.read_text(encoding='utf-8'))
    if data.get('status') != 'COMPLETE' or data['source_manifest_sha256'] != SOURCE_SHA:
        raise ValueError('only the completed fixed context preparation is accepted')
    if sha256(data['source_manifest']) != SOURCE_SHA:
        raise ValueError('original annotation manifest changed')
    samples = data['samples']
    if Counter(s['split'] for s in samples) != {'train': 23, 'validation': 6}:
        raise ValueError('expected unchanged 23 training / 6 development split')
    if len({s['id'] for s in samples}) != 29:
        raise ValueError('sample identifiers must be unique')
    original = {s['id']: s for s in json.loads(Path(data['source_manifest']).read_text())['samples']}
    identities = {}
    for sample in samples:
        source = original[sample['id']]
        if (sample['split'] != source['split'] or sample['mask_sha256'] != source['mask_sha256']
                or sample['current']['image_sha256'] != source['image_sha256']
                or sample['source_state'] != source['source_state']):
            raise ValueError('annotation identity, split, or source status changed')
        history = sample['history']
        if len(history) != 2 or valid_past_frames(sample['current'], list(reversed(history))) != history:
            raise ValueError('two actual, strictly causal frames within 0.25 s required')
        for frame in [sample['current']] + history:
            for key in [('stamp', frame['sequence_id'], frame['header_ns']),
                        ('rgb', frame['rgb_sha256']), ('image', frame['image_sha256'])]:
                if key in identities and identities[key] != sample['split']:
                    raise ValueError('training/development context identity overlap')
                identities[key] = sample['split']
    return data


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def restore_logits(logits, geometry):
    import torch
    with torch.inference_mode():
        up = torch.nn.functional.interpolate(logits.float(), (SIZE, SIZE), mode='bilinear', align_corners=False)
        grid = up.softmax(1)[0].permute(1, 2, 0).cpu().numpy()
    full = restore_probabilities(grid, ImageGeometry(**geometry))
    confidence = full.max(-1)
    argmax = full.argmax(-1).astype(np.uint16)
    labels = argmax.copy(); labels[confidence < THRESHOLD] = UNKNOWN
    return labels, confidence, argmax, full


def cache_features(args, data, sequence):
    import torch
    from .engine import SegformerPredictor
    cache = args.output / 'cache'; cache.mkdir()
    if sha256(args.model / 'model.safetensors') != MODEL_SHA:
        raise ValueError('only fixed agricultural dark300 checkpoint accepted')
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    predictor = SegformerPredictor(str(args.model), confidence_threshold=THRESHOLD)
    if [predictor.labels[i] for i in range(4)] != NAMES or predictor.processor.do_reduce_labels:
        raise ValueError('checkpoint must preserve the exact four-class contract')
    model = predictor.model.eval().requires_grad_(False)
    before = state_digest(model)
    fill = tuple(round(float(x) * 255) for x in predictor.processor.image_mean)
    captured = {}
    def capture(module, inputs):
        captured['features'] = torch.nn.functional.adaptive_avg_pool2d(inputs[0], (32, 32)).detach()
    hook = model.decode_head.classifier.register_forward_pre_hook(capture)
    frames = {}
    for sample in data['samples']:
        for frame in [sample['current']] + sample['history']:
            frames.setdefault(frame['image_sha256'], frame)
    for frame in sequence:
        frames.setdefault(frame['image_sha256'], frame)
    entries, parity, timing = {}, [], []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        for index, (key, frame) in enumerate(frames.items()):
            rgb = checked_image(frame)
            canvas, geometry = letterbox(rgb, SIZE, SIZE, fill)
            pixels = predictor.processor(images=canvas, do_resize=False, return_tensors='pt')['pixel_values'].to('cuda')
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.inference_mode():
                logits = model(pixel_values=pixels).logits.float()
                feature = captured.pop('features').float()
            torch.cuda.synchronize(); elapsed = (time.perf_counter() - t) * 1000
            if feature.shape != (1, 256, 32, 32) or logits.shape != (1, 4, 128, 128):
                raise ValueError('unexpected B0 preclassifier/native-logit dimensions')
            arrays = dict(feature=feature.cpu().numpy(), logits=logits.cpu().numpy())
            if any(not np.isfinite(a).all() for a in arrays.values()):
                raise FloatingPointError('nonfinite cached features/logits')
            path = cache / (key + '.npz'); np.savez(path, **arrays)
            entry = dict(frame=frame, file=str(path), sha256=sha256(path),
                         geometry=asdict(geometry), base_forward_ms=elapsed)
            entries[key] = entry; timing.append(elapsed)
            for sample in data['samples']:
                if sample['split'] == 'validation' and sample['current']['image_sha256'] == key:
                    restored = restore_logits(logits, entry['geometry'])
                    actual = predictor.predict(rgb, return_probabilities=True)
                    difference = float(np.max(np.abs(restored[3] - actual[3])))
                    changed = int(np.count_nonzero(restored[0] != actual[0]))
                    if changed or difference > 1e-6:
                        raise AssertionError('cached native-logit restoration differs from full-probability base')
                    parity.append(dict(sample_id=sample['id'], labels_changed=changed,
                                       max_abs_probability_difference=difference))
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(frames):
                progress(args.output, 'cache_features', completed=index + 1, total=len(frames))
        if len(parity) != 6:
            raise AssertionError('all six development anchors require baseline parity checks')
        counts = np.zeros(4, np.int64); targets = {}
        for sample in data['samples']:
            rgb = checked_image(sample['current'])
            truth = checked_mask(sample, rgb.shape[:2])
            prepared, target = prepare_pair(rgb, truth, SIZE, fill, rng=None)
            expected, _ = letterbox(rgb, SIZE, SIZE, fill)
            if not np.array_equal(prepared, expected):
                raise AssertionError('target preprocessing differs from frozen model input')
            path = cache / (sample['id'] + '_target.npy')
            np.save(path, target, allow_pickle=False)
            targets[sample['id']] = dict(file=str(path), sha256=sha256(path))
            if sample['split'] == 'train':
                counts += np.bincount(target[target != 255], minlength=4)
        if not np.all(counts > 0):
            raise ValueError('all four classes need human training support')
        after = state_digest(model)
        if before != after or model.training or any(p.requires_grad for p in model.parameters()):
            raise AssertionError('base parameters, buffers, or frozen evaluation mode changed')
        weights = np.clip(np.sqrt(counts.sum() / (4 * counts)), .5, 3); weights /= weights.mean()
        report = dict(status='COMPLETE', frames=entries, targets=targets, source_model=str(args.model),
                      source_model_sha256=MODEL_SHA, contexts_manifest_sha256=sha256(args.manifest),
                      sequence_manifest_sha256=sha256(args.sequence_manifest) if args.sequence_manifest else None,
                      base_state_sha256_before=before, base_state_sha256_after=after,
                      base_frozen_including_buffers=True, feature_shape=[1,256,32,32],
                      native_logits_shape=[1,4,128,128], dtype='float32', input_size=SIZE,
                      fill_rgb=list(fill), training_class_pixels=counts.tolist(), loss_weights=weights.tolist(),
                      six_development_baseline_parity=parity, base_forward_ms=timing,
                      seconds=time.perf_counter()-start, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      runtime=dict(torch=torch.__version__, numpy=np.__version__))
        write_json(cache / 'manifest.json', report)
    finally:
        hook.remove()
    del predictor, model, pixels, logits, feature, arrays, captured
    gc.collect(); torch.cuda.empty_cache()
    return report


def load_cache(entry):
    if sha256(entry['file']) != entry['sha256']:
        raise ValueError('feature cache hash mismatch')
    with np.load(entry['file'], allow_pickle=False) as data:
        feature, logits = data['feature'].copy(), data['logits'].copy()
    if feature.dtype != np.float32 or logits.dtype != np.float32:
        raise ValueError('only genuine FP32 caches accepted')
    return feature, logits


def batch_schedule(ids):
    rng = random.Random(SEED); queue, result = [], []
    for _ in range(STEPS):
        while len(queue) < BATCH:
            order = list(ids); rng.shuffle(order); queue.extend(order)
        result.append(queue[:BATCH]); queue = queue[BATCH:]
    return result


def new_adapter():
    import torch
    from .temporal_attention import TemporalResidual
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    return TemporalResidual().to('cuda')


def train_adapters(args, data, cache):
    import torch
    from .temporal_attention import fused_logits
    records, memory = {}, {}
    for sample in data['samples']:
        if sample['split'] != 'train':
            continue
        for frame in [sample['current']] + sample['history']:
            key = frame['image_sha256']
            if key not in memory:
                memory[key] = load_cache(cache['frames'][key])
        target_entry = cache['targets'][sample['id']]
        if sha256(target_entry['file']) != target_entry['sha256']:
            raise ValueError('cached human target changed')
        records[sample['id']] = (sample, np.load(target_entry['file'], allow_pickle=False))
    schedule = batch_schedule(list(records))
    write_json(args.output / 'batch_schedule.json', schedule)
    schedule_sha = sha256(args.output / 'batch_schedule.json')
    weights = torch.tensor(cache['loss_weights'], dtype=torch.float32, device='cuda')
    reports = {}; initialization = None
    for arm in ARMS[1:]:
        folder = args.output / arm; folder.mkdir()
        adapter = new_adapter().train()
        initial = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        initial_hash = state_digest(adapter)
        if initialization is not None and initial_hash != initialization:
            raise AssertionError('capacity-control initializations must match exactly')
        initialization = initial_hash
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001, weight_decay=.01)
        losses, exposures = [], Counter()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
        report = dict(status='TRAINING', arm=arm, seed=SEED, steps=STEPS, batch_size=BATCH,
                      initialization_sha256=initial_hash, batch_schedule_sha256=schedule_sha,
                      validation_used_by_optimizer=False, checkpoint_selection='fixed step 300',
                      base_model_loaded_during_training=False, new_image_augmentation=False,
                      train_sample_ids=list(records), loss_weights=cache['loss_weights'])
        write_json(folder / 'training_report.json', report)
        with (folder / 'loss.jsonl').open('w', encoding='utf-8') as log:
            for step, ids in enumerate(schedule, 1):
                current, histories, bases, labels = [], [[], []], [], []
                for sid in ids:
                    sample, target = records[sid]; exposures[sid] += 1
                    feature, base = memory[sample['current']['image_sha256']]
                    current.append(feature); bases.append(base); labels.append(target)
                    for age in range(2):
                        h = feature if arm == ARMS[1] else memory[sample['history'][age]['image_sha256']][0]
                        histories[age].append(h)
                current = torch.from_numpy(np.concatenate(current)).to('cuda')
                histories = [torch.from_numpy(np.concatenate(h)).to('cuda') for h in histories]
                bases = torch.from_numpy(np.concatenate(bases)).to('cuda')
                labels = torch.from_numpy(np.stack(labels)).long().to('cuda')
                factor = step / 10 if step <= 10 else .1 + .9 * (1 - (step - 10) / (STEPS - 10)) ** .9
                optimizer.param_groups[0]['lr'] = .001 * factor
                optimizer.zero_grad(set_to_none=True)
                logits = fused_logits(adapter, current, histories, bases)
                up = torch.nn.functional.interpolate(logits, (SIZE, SIZE), mode='bilinear', align_corners=False)
                if step == 1:
                    if not torch.equal(logits, bases):
                        raise AssertionError('zero adapter must start exactly at frozen base logits')
                    up.retain_grad()
                loss = torch.nn.functional.cross_entropy(up, labels, weight=weights, ignore_index=255)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite adapter loss')
                loss.backward()
                if step == 1:
                    if torch.count_nonzero(up.grad.permute(0,2,3,1)[labels == 255]):
                        raise AssertionError('ignored target produced an output gradient')
                    report['ignored_output_gradient_zero'] = True
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); value = float(loss.detach()); losses.append(value)
                log.write(json.dumps(dict(step=step, sample_ids=ids, loss=value,
                                           gradient_norm_before_clip=float(norm), lr=optimizer.param_groups[0]['lr'])) + '\n')
                if step == 1 or step % 25 == 0 or step == STEPS:
                    log.flush(); progress(args.output, 'train_adapter', arm=arm, step=step, steps=STEPS, loss=value)
        torch.cuda.synchronize()
        changes = {name: float((value.detach().cpu() - initial[name]).abs().max())
                   for name, value in adapter.state_dict().items() if name in dict(adapter.named_parameters())}
        if changes['output.weight'] <= 0 or any(changes[name] <= 0 for name in ('query.weight', 'key.weight', 'value.weight')):
            raise AssertionError('adapter projection and attention parameters must actually update')
        path = folder / 'adapter.pt'
        torch.save({name: value.detach().cpu() for name, value in adapter.state_dict().items()}, path)
        report.update(status='COMPLETE', training_seconds=time.perf_counter()-start,
                      optimizer_steps=STEPS, loss_first_25_mean=float(np.mean(losses[:25])),
                      loss_last_25_mean=float(np.mean(losses[-25:])), parameter_max_abs_updates=changes,
                      training_sample_exposures=dict(exposures), checkpoint=str(path), checkpoint_sha256=sha256(path),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(folder / 'training_report.json', report); reports[arm] = report
        del adapter, optimizer, current, histories, bases, labels, logits, up, loss
        gc.collect(); torch.cuda.empty_cache()
    return reports


def load_adapters(args, reports):
    import torch
    result = {}
    for arm in ARMS[1:]:
        checkpoint = args.output / arm / 'adapter.pt'
        if sha256(checkpoint) != reports[arm]['checkpoint_sha256']:
            raise ValueError('adapter checkpoint hash mismatch')
        adapter = new_adapter()
        adapter.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        result[arm] = adapter.eval().requires_grad_(False)
    return result


def predict_arms(current, history, cache, adapters):
    import torch
    from .temporal_attention import fused_logits
    entry = cache['frames'][current['image_sha256']]
    feature, base = load_cache(entry)
    feature = torch.from_numpy(feature).to('cuda'); base = torch.from_numpy(base).to('cuda')
    past = [torch.from_numpy(load_cache(cache['frames'][h['image_sha256']])[0]).to('cuda') for h in history]
    result, timing = {}, {}
    with torch.inference_mode():
        for arm in ARMS:
            torch.cuda.synchronize(); t = time.perf_counter()
            if arm == ARMS[0]:
                logits = base
            else:
                memories = ([feature, feature] if arm == ARMS[1] else past) if len(past) == 2 else []
                logits = fused_logits(adapters[arm], feature, memories, base)
            torch.cuda.synchronize(); timing[arm] = (time.perf_counter()-t)*1000
            labels, confidence, argmax, _ = restore_logits(logits, entry['geometry'])
            result[arm] = (labels, confidence, argmax)
    return result, timing


def error_changes(truth, baseline, prediction):
    reviewed = truth < 4; base_ok = baseline == truth; new_ok = prediction == truth
    return dict(reviewed_pixels=int(reviewed.sum()), repaired_pixels=int((reviewed & ~base_ok & new_ok).sum()),
                newly_wrong_pixels=int((reviewed & base_ok & ~new_ok).sum()),
                reviewed_label_changes=int((reviewed & (baseline != prediction)).sum()),
                per_class=[dict(class_id=c, repaired_pixels=int(((truth == c) & ~base_ok & new_ok).sum()),
                                newly_wrong_pixels=int(((truth == c) & base_ok & ~new_ok).sum())) for c in range(4)])


def evaluate_samples(args, data, cache, adapters):
    from .temporal_attention import valid_past_frames
    folder = args.output / 'evaluation'; folder.mkdir()
    matrices = {split: {arm: np.zeros((4,5), np.int64) for arm in ARMS} for split in ('train', 'validation')}
    rows = []
    for index, sample in enumerate(data['samples']):
        history = valid_past_frames(sample['current'], list(reversed(sample['history'])))
        predicted, timing = predict_arms(sample['current'], history, cache, adapters)
        truth = checked_mask(sample, sample['current']['shape_hw'])
        dest = folder / sample['id']; dest.mkdir()
        row = dict(sample_id=sample['id'], split=sample['split'], image=sample['current']['image'],
                   image_sha256=sample['current']['image_sha256'], mask=sample['mask'], mask_sha256=sample['mask_sha256'],
                   history_header_ns=[h['header_ns'] for h in history], source_state=sample['source_state'], arms={})
        for arm, (labels, confidence, argmax) in predicted.items():
            path = dest / (arm + '.png'); Image.fromarray(labels).save(path)
            cp = dest / (arm + '_confidence.npy'); np.save(cp, confidence, allow_pickle=False)
            ap = dest / (arm + '_argmax.png'); Image.fromarray(argmax).save(ap)
            matrix = confusion(truth, labels); matrices[sample['split']][arm] += matrix
            row['arms'][arm] = dict(labels=str(path), labels_sha256=sha256(path), confidence=str(cp),
                confidence_sha256=sha256(cp), argmax=str(ap), argmax_sha256=sha256(ap),
                confusion_4x5=matrix.tolist(), scores=scores(matrix),
                changed_from_baseline=error_changes(truth, predicted[ARMS[0]][0], labels),
                unknown_fraction=float(np.mean(labels == UNKNOWN)),
                class_fraction=[float(np.mean(labels == c)) for c in range(4)],
                cached_logit_adapter_ms=timing[arm])
        rows.append(row); write_json(dest / 'result.json', row)
        progress(args.output, 'evaluate_samples', completed=index+1, total=29)
    groups = {split: {arm: dict(confusion_4x5=m.tolist(), scores=scores(m)) for arm,m in arms.items()}
              for split,arms in matrices.items()}
    report = dict(status='COMPLETE', frames=rows, groups=groups, threshold=THRESHOLD,
                  restoration='full-softmax canonical uint16 coordinate mapping', source_model_sha256=MODEL_SHA,
                  unlabelled_truth_ignored=True, unknown_predictions_count_as_misses=True,
                  train_metrics_are_resubstitution=True, development_reused=True,
                  independent_field_accuracy_established=False, checkpoint_selection='fixed step 300')
    write_json(folder / 'report.json', report)
    return report


def prepare_sequence(path):
    if path is None:
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    frames = data['frames']
    if len(frames) != 120 or len({f['sequence_id'] for f in frames}) != 3:
        raise ValueError('only the existing three-clip / 120-frame pilot is permitted')
    result = []
    for index, row in enumerate(frames):
        item = dict(row); item['shape_hw'] = [item['height'], item['width']]; item['index'] = index
        result.append(item)
    return result


def evaluate_sequence(args, sequence, cache, adapters):
    from .temporal_attention import valid_past_frames
    folder = args.output / 'sequence'; folder.mkdir()
    history, rows = [], []
    for index, frame in enumerate(sequence):
        past = valid_past_frames(frame, history)
        # A discontinuity discards the entire pre-gap history, including later reuse.
        if history and not past:
            history = []
        predicted, timing = predict_arms(frame, past, cache, adapters)
        dest = folder / ('%04d' % index); dest.mkdir()
        row = dict(index=index, frame_index=frame['frame_index'], sequence_id=frame['sequence_id'],
                   header_ns=frame['header_ns'], image=frame['image'], image_sha256=frame['image_sha256'],
                   source_state=frame['source_state'], history_frames=len(past),
                   history_header_ns=[h['header_ns'] for h in past], arms={})
        for arm, (labels, _, _) in predicted.items():
            path = dest / (arm + '.png'); Image.fromarray(labels).save(path)
            row['arms'][arm] = dict(labels=str(path), labels_sha256=sha256(path),
                unknown_fraction=float(np.mean(labels == UNKNOWN)),
                class_fraction=[float(np.mean(labels == c)) for c in range(4)],
                changed_from_baseline_fraction=float(np.mean(labels != predicted[ARMS[0]][0])),
                cached_logit_adapter_ms=timing[arm])
        rows.append(row); history = (history + [frame])[-2:]
        if index == 0 or (index+1) % 10 == 0:
            progress(args.output, 'sequence_inference', completed=index+1, total=len(sequence))
    write_json(folder / 'prediction_manifest.json', dict(status='COMPLETE', frames=rows))
    return rows


def sequence_metrics(args, frames):
    import cv2
    from .continuity import Settings, alignment, estimate_flow, pair_metrics
    cv2.setNumThreads(1)
    previous = None
    for index, row in enumerate(frames):
        rgb = np.asarray(Image.open(row['image']).convert('RGB'))
        current = {arm: np.asarray(Image.open(v['labels']), dtype=np.uint16) for arm,v in row['arms'].items()}
        if (previous and previous['row']['sequence_id'] == row['sequence_id']
                and 0 < row['header_ns']-previous['row']['header_ns'] <= 250_000_000
                and rgb.shape == previous['rgb'].shape):
            start = time.perf_counter()
            backward, forward = estimate_flow(rgb, previous['rgb'])
            mapping = alignment(backward, forward, Settings())
            row['common_pair_flow_ms'] = (time.perf_counter()-start)*1000
            for arm in ARMS:
                row['arms'][arm]['previous_frame'] = pair_metrics(current[arm], previous['labels'][arm], mapping)
        previous = dict(row=row, rgb=rgb, labels=current)
        if index == 0 or (index+1) % 10 == 0:
            progress(args.output, 'sequence_common_flow_metrics', completed=index+1, total=len(frames))
    report = dict(status='COMPLETE', frames=frames, threshold=THRESHOLD, source_state='INVALID',
                  common_flow_support_for_all_arms=True, continuity_is_not_accuracy=True,
                  unknown_transitions_count=True, recursive_history=False, max_history_age_s=.25,
                  source_manifest_sha256=sha256(args.sequence_manifest), model_sha256=MODEL_SHA,
                  timing_note='Cached-logit adapter time excludes base inference, transfer, restoration and IO; flow is CPU analysis only.')
    write_json(args.output / 'sequence' / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu-lock', type=Path, required=True)
    parser.add_argument('--sequence-manifest', type=Path)
    args = parser.parse_args()
    for name in ('manifest', 'output', 'model', 'gpu_lock', 'sequence_manifest'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError('choose an unused experiment directory; failed runs remain preserved')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('verified Jetson CUDA runtime required')
        torch.set_num_threads(2)
        progress(args.output, 'audit_contexts')
        data = validate_contexts(args.manifest)
        sequence = prepare_sequence(args.sequence_manifest)
        # Existing protected development clip identities must not enter training.
        protected_stamps = {f['header_ns'] for f in sequence if f['split'] == 'validation'}
        protected_rgb = {f['rgb_sha256'] for f in sequence if f['split'] == 'validation'}
        for sample in data['samples']:
            if sample['split'] == 'train' and any(f['header_ns'] in protected_stamps
                    or f['rgb_sha256'] in protected_rgb for f in [sample['current']] + sample['history']):
                raise ValueError('training context overlaps existing development video frames')
        run_manifest = dict(status='RUNNING', arguments={k: str(v) if v is not None else None for k,v in vars(args).items()},
                            model_sha256=MODEL_SHA, annotation_manifest_sha256=SOURCE_SHA,
                            code_sha256=sha256(__file__), seed=SEED, steps_per_adapter=STEPS, methods=list(ARMS),
                            architecture='CFFM-inspired small attention residual, not official CFFM reproduction')
        write_json(args.output / 'run_manifest.json', run_manifest)
        with gpu_lock(args.gpu_lock):
            cache = cache_features(args, data, sequence)
            trained = train_adapters(args, data, cache)
            adapters = load_adapters(args, trained)
            evaluate_samples(args, data, cache, adapters)
            sequence_rows = evaluate_sequence(args, sequence, cache, adapters) if sequence else []
            del adapters
            gc.collect(); torch.cuda.empty_cache()
        if sequence_rows:
            sequence_metrics(args, sequence_rows)
        if sha256(args.model / 'model.safetensors') != MODEL_SHA or sha256(data['source_manifest']) != SOURCE_SHA:
            raise AssertionError('protected checkpoint or annotation source changed')
        run_manifest.update(status='COMPLETE', source_model_and_annotation_manifest_unchanged=True,
                            checkpoints={arm: r['checkpoint_sha256'] for arm,r in trained.items()})
        write_json(args.output / 'run_manifest.json', run_manifest)
        write_json(args.output / 'progress.json', dict(status='COMPLETE', stage='complete'))
        print(json.dumps({'status': 'COMPLETE', 'output': str(args.output)}), flush=True)
    except BaseException as error:
        write_json(args.output / 'failure.json', dict(status='FAILED', error=repr(error), traceback=traceback.format_exc()))
        write_json(args.output / 'progress.json', dict(status='FAILED', error=repr(error)))
        raise


if __name__ == '__main__':
    main()
