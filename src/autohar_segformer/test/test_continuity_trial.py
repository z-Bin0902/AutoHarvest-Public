"""Temporary synthetic fixtures test the runner, not agricultural accuracy."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from autohar_segformer.continuity_trial import NAMES, run


class CachedSequenceTests(unittest.TestCase):
    def make_manifest(self, root, specifications):
        frames = []
        for index, (sequence, stamp, size) in enumerate(specifications):
            p = np.full((size, size, 4), 0.01, np.float32); p[..., 0] = 0.97
            p[0, 0] = 0.25
            path = root / ('input_%d.npz' % index)
            np.savez_compressed(path, probabilities=p, rgb=np.full((size, size, 3), 100, np.uint8))
            frames.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'timestamp_s': stamp, 'sequence_id': sequence})
        manifest = {'classes': NAMES, 'unknown_id': 65535, 'probability_source': 'model_softmax',
                    'source_state': 'SYNTHETIC_TEST_ONLY', 'checkpoint_sha256': 'synthetic-no-model', 'frames': frames}
        target = root / 'manifest.json'
        target.write_text(json.dumps(manifest), encoding='utf-8')
        return target

    def test_literal_three_frame_window_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); manifest = self.make_manifest(root, [('a', i*0.05, 24) for i in range(5)])
            report = run(manifest, root/'result')
            self.assertEqual([r['history_frames'] for r in report['frames']], [0, 1, 2, 2, 2])
            self.assertEqual(report['source_state'], 'SYNTHETIC_TEST_ONLY')
            self.assertIsNone(report['human_label_scores'])
            for row in report['frames']:
                for arm in row['arms'].values():
                    self.assertEqual(arm['changed_from_raw_fraction'], 0)
            with self.assertRaises(FileExistsError): run(manifest, root/'result')

    def test_sequence_size_gap_and_time_reversal_reset(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            specs = [('a', 0, 24), ('a', .05, 24), ('b', .10, 24),
                     ('b', .15, 28), ('b', 1.0, 28), ('b', .9, 28)]
            report = run(self.make_manifest(root, specs), root/'result')
            self.assertEqual([r['history_reset'] for r in report['frames']],
                             [None, None, 'sequence_changed', 'size_changed', 'timestamp_gap', 'timestamp_not_increasing'])

    def test_human_unknown_ignored_and_unknown_prediction_counts_as_miss(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path = self.make_manifest(root, [('a', 0, 24)])
            mask = np.full((24, 24), 65535, np.uint16); mask[0, 0] = 0; mask[1, 1] = 0
            mask_path = root/'truth.png'; Image.fromarray(mask).save(mask_path)
            manifest = json.loads(path.read_text())
            manifest['frames'][0]['human_mask'] = {'file': mask_path.name, 'sha256': hashlib.sha256(mask_path.read_bytes()).hexdigest()}
            path.write_text(json.dumps(manifest), encoding='utf-8')
            report = run(path, root/'result')
            for arm in report['human_label_scores'].values():
                self.assertEqual(arm['confusion_4x5'][0], [1, 0, 0, 0, 1])
                self.assertEqual(arm['iou'][0], .5)

    def test_input_hash_and_probability_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path = self.make_manifest(root, [('a', 0, 24)])
            manifest = json.loads(path.read_text()); manifest['probability_source'] = 'hard_labels_one_hot'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(ValueError): run(path, root/'result1')
            manifest['probability_source'] = 'model_softmax'; manifest['frames'][0]['sha256'] = 'wrong'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(ValueError): run(path, root/'result2')


if __name__ == '__main__':
    unittest.main(verbosity=2)
