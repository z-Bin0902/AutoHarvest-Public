"""Behavioral regressions for persistence, independent evidence and causal updates."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from semantic_core import *

BASE = 1791437610000000000


def sample(t=0, label=0, xyz=None, probability=None, **kwargs):
    xyz = np.asarray(xyz if xyz is not None else [[1., 2., 0.]], dtype=float)
    p = np.full((len(xyz), 4), .02)
    p[:, label] = .94
    if probability is not None:
        p = np.broadcast_to(probability, (len(xyz), 4)).copy()
    stamp = BASE + round(t * 1e9)
    data = dict(packet_id=f'packet-{t}', timestamp_ns=stamp, session='synthetic',
                model_id='test-model-sha', frame_id='enu', origin=(47., 133., 80.), pose_chain=1,
                xyz=xyz, probability=p, pixels=np.column_stack([np.arange(len(xyz)), np.zeros(len(xyz), int)]),
                valid=np.ones(len(xyz), bool), point_index=np.arange(len(xyz)),
                point_time_ns=np.full(len(xyz), stamp, np.int64),
                source=dict(camera_stamp_ns=stamp, lidar_stamp_ns=stamp, frame_file='synthetic-contract-case'))
    data.update(kwargs)
    return Observation(**data)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = FusionConfig()
        self.m = PersistentSemanticMap(self.cfg, model_id='test-model-sha', frame_id='enu',
                                       origin=(47., 133., 80.), session='synthetic')
        self.key = (4, 8, 0)

    def state(self, t=0):
        return self.m.state(self.key, BASE + round(t * 1e9))

    def test_class_zero_is_valid(self):
        self.m.observe(sample()); self.assertEqual(self.state()['semantic'], 0)

    def test_unseen_is_65535(self):
        self.assertEqual(self.state()['semantic'], 65535)

    def test_age_does_not_erase_or_decay_stored_state(self):
        self.m.observe(sample()); original = self.state()
        aged = self.state(86400)
        for k in ['semantic', 'probability', 'confidence', 'last_valid_ns', 'stable_source']:
            self.assertEqual(original[k], aged[k])
        self.assertTrue(aged['flags'] & AGED)
        self.assertEqual(aged['recent_count'], 0)

    def test_same_voxel_many_points_are_one_observation(self):
        self.m.observe(sample(xyz=[[1., 2., 0.]] * 100))
        self.assertEqual(self.state()['observation_count'], 1)

    def test_repeated_pixel_does_not_outvote_other_pixel(self):
        o = sample(xyz=[[1., 2., 0.]] * 101)
        o.pixels[:100] = [2, 2]; o.pixels[100] = [3, 2]
        o.probability[-1] = [.02, .94, .02, .02]
        self.m.observe(o)
        np.testing.assert_allclose(self.state()['latest_probability'], [.48, .48, .02, .02])

    def test_identical_packet_is_rejected(self):
        self.m.observe(sample()); before = copy.deepcopy(self.m.records)
        self.assertEqual(self.m.observe(sample())['reason'], 'duplicate_packet')
        self.assertEqual(before, self.m.records)

    def test_same_camera_new_cloud_does_not_add_same_voxel_evidence(self):
        self.m.observe(sample())
        o = sample(packet_id='second-cloud', xyz=[[1., 2., 0.], [2., 2., 0.]])
        o.source['lidar_stamp_ns'] += 1000
        self.m.observe(o)
        self.assertEqual(self.state()['observation_count'], 1)
        self.assertEqual(self.m.state((8, 8, 0), BASE)['observation_count'], 1)

    def test_unseen_or_occluded_points_do_not_overwrite(self):
        self.m.observe(sample())
        o = sample(2, 3); o.valid[:] = False
        self.assertEqual(self.m.observe(o)['reason'], 'no_valid_visible_points')
        self.assertEqual(self.state(2)['semantic'], 0)
        self.assertEqual(self.state(2)['last_ns'], BASE)

    def test_low_confidence_preserves_last_valid_source(self):
        self.m.observe(sample())
        self.m.observe(sample(1, probability=[.25] * 4))
        s = self.state(1)
        self.assertEqual(s['semantic'], 0)
        self.assertEqual(s['last_valid_ns'], BASE)
        self.assertEqual(s['latest_source']['camera_stamp_ns'], BASE+10**9)
        self.assertTrue(s['flags'] & UNCERTAIN)

    def test_conflict_is_explicit_before_class_switch(self):
        self.m.observe(sample())
        self.m.observe(sample(1, 2))
        self.assertEqual(self.state(1)['semantic'], 0)
        self.assertTrue(self.state(1)['flags'] & CONFLICT)
        self.assertEqual(self.state(1)['pending_count'], 1)
        self.m.observe(sample(2, 2))
        result = self.m.observe(sample(3, 2))
        self.assertEqual(self.state(3)['semantic'], 2)
        self.assertEqual(len(result['changes']), 1)
        self.assertEqual(len(result['changes'][0]['evidence']), 3)

    def test_long_history_cannot_permanently_block_change(self):
        for t in range(100): self.m.observe(sample(t))
        for t in range(100, 103): self.m.observe(sample(t, 2))
        self.assertEqual(self.state(102)['semantic'], 2)

    def test_revisit_does_not_count_old_pending_evidence(self):
        self.m.observe(sample()); self.m.observe(sample(1, 2)); self.m.observe(sample(2, 2))
        self.m.observe(sample(100, 2))
        self.assertEqual(self.state(100)['semantic'], 0)
        self.assertEqual(self.state(100)['pending_count'], 1)

    def test_pose_chain_reset_preserves_stable_but_resets_window(self):
        self.m.observe(sample()); self.m.observe(sample(1, 2))
        self.m.observe(sample(2, 2, pose_chain=2))
        self.assertEqual(self.state(2)['semantic'], 0)
        self.assertEqual(self.state(2)['recent_count'], 1)
        self.assertEqual(self.state(2)['pending_count'], 1)

    def test_geometry_clear_is_separate_from_semantics_and_work(self):
        self.m.observe(sample())
        self.m.note_geometry_clear([self.key])
        self.assertEqual(self.state()['semantic'], 0)
        self.assertFalse(self.state()['harvest_confirmed'])

    def test_missing_pose_is_rejected_without_mutation(self):
        self.m.observe(sample()); before = copy.deepcopy(self.m.records)
        result = self.m.observe(sample(2, 2, pose_valid=False, rejection_reason='real_pose_gap'))
        self.assertEqual(result['reason'], 'real_pose_gap')
        self.assertEqual(before, self.m.records)

    def test_pairing_limit(self):
        o = sample(); o.source['lidar_stamp_ns'] += 70000000
        self.assertEqual(self.m.observe(o)['reason'], 'camera_pair_exceeds_limit')
        self.assertFalse(self.m.records)

    def test_rejected_pose_gap_breaks_confirmation_without_erasing_history(self):
        self.m.observe(sample()); self.m.observe(sample(1, 2)); self.m.observe(sample(2, 2))
        self.m.observe(sample(3, 2, pose_valid=False))
        self.m.observe(sample(4, 2))
        self.assertEqual(self.state(4)['semantic'], 0)
        self.assertEqual(self.state(4)['pending_count'], 1)
        self.assertEqual(self.state(4)['recent_count'], 1)

    def test_out_of_order_is_rejected(self):
        self.m.observe(sample(2))
        self.assertEqual(self.m.observe(sample(1, 2))['reason'], 'out_of_order')
        self.assertEqual(self.state(2)['semantic'], 0)

    def test_late_input_after_rejected_gap_is_rejected(self):
        self.m.observe(sample(0));self.m.observe(sample(10,pose_valid=False))
        self.assertEqual(self.m.observe(sample(5,2))['reason'],'out_of_order')
        self.assertEqual(self.state(10)['semantic'],0)

    def test_external_snapshot_cannot_mutate_map(self):
        self.m.observe(sample());s=self.state()
        s['probability'][0]=0;s['stable_source']['point_index']=-99
        self.assertAlmostEqual(self.state()['probability'][0],.94)
        self.assertEqual(self.state()['stable_source']['point_index'],0)

    def test_no_double_compensation(self):
        with self.assertRaises(ValueError): self.m.observe(sample(coordinate_space='lidar_at_camera_time'))
        with self.assertRaises(ValueError): self.m.observe(sample(compensation='deskew_again'))

    def test_bindings_prevent_mixing_models_origins_or_sessions(self):
        for change in [dict(model_id='other'), dict(origin=(0., 0., 0.)), dict(session='other'), dict(frame_id='other')]:
            with self.assertRaises(ValueError): self.m.observe(sample(**change))

    def test_invalid_probabilities_are_not_unknown_class_votes(self):
        for p in [[0., 0., 0., 0.], [-.1, 1.1, 0., 0.], [float('nan'), 0., 0., 1.]]:
            with self.assertRaises(ValueError): self.m.observe(sample(probability=p))

    def test_recent_memory_and_packet_memory_bounded(self):
        for i in range(300): self.m.observe(sample(i / 10))
        self.assertLessEqual(len(self.m.records[self.key]['recent']), 8)
        self.assertLessEqual(len(self.m.packet_ids), 256)

    def test_queries_are_pure_and_no_future_evidence(self):
        self.m.observe(sample(3)); before = copy.deepcopy(self.m.records)
        self.state(100); self.state(10000)
        self.assertEqual(before, self.m.records)
        with self.assertRaises(ValueError): self.state(2)

    def test_checkpoint_resume_is_identical(self):
        for i in range(4): self.m.observe(sample(i))
        self.m.observe(sample(4, 2))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'checkpoint.json'; self.m.save(p)
            resumed = PersistentSemanticMap.load(p, config=self.cfg, binding=self.m.binding)
            for i in range(5, 9):
                self.m.observe(sample(i, 2)); resumed.observe(sample(i, 2))
            self.assertEqual(self.m.records, resumed.records)
            self.assertEqual(self.m.stats, resumed.stats)
            with self.assertRaises(ValueError):
                PersistentSemanticMap.load(p, config=replace(self.cfg, switch_frames=2), binding=self.m.binding)


if __name__ == '__main__':
    unittest.main(verbosity=2)
