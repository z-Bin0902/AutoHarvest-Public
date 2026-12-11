"""CPU-only control-flow checks; no model, checkpoint, source data, or GPU."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock
import numpy as np
from autohar_segformer import temporal_trial as trial


class SequenceWindowTests(unittest.TestCase):
    def run_frames(self, sequences):
        frames = []
        for index, (name, stamp) in enumerate(sequences):
            frames.append(dict(sequence_id=name, header_ns=stamp, shape_hw=[2, 2],
                               frame_index=index, image='unused.png', image_sha256='unused',
                               source_state='INVALID'))
        active = []
        def prediction(current, past, cache, adapters):
            active.append(len(past) == 2)
            labels = np.zeros((2, 2), np.uint16)
            return ({arm: (labels, np.ones((2, 2), np.float32), labels) for arm in trial.ARMS},
                    {arm: 0. for arm in trial.ARMS})
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(trial, 'predict_arms', side_effect=prediction), \
                    mock.patch.object(trial, 'progress'):
                rows = trial.evaluate_sequence(SimpleNamespace(output=Path(tmp)), frames, {}, {})
        return [row['history_frames'] for row in rows], active

    def test_actual_sequence_loop_warms_up_and_resets_at_new_clip(self):
        sizes, active = self.run_frames([(s, i * 100000000) for s in ('a', 'b') for i in range(3)])
        self.assertEqual(sizes, [0, 1, 2, 0, 1, 2])
        self.assertEqual(active, [False, False, True, False, False, True])

    def test_age_limit_prevents_fusion_across_dropped_frame(self):
        # t-1 is 0.2 s old, but t-2 is 0.3 s old and exceeds the fixed 0.25 s age.
        sizes, active = self.run_frames([('a', t) for t in
                                        (0, 100000000, 200000000, 400000000, 500000000, 600000000)])
        self.assertEqual(sizes, [0, 1, 2, 0, 1, 2])
        self.assertEqual(active, [False, False, True, False, False, True])


if __name__ == '__main__':
    unittest.main()
