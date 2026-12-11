"""Synthetic correctness tests; these do not establish video accuracy."""
import unittest

import numpy as np

from autohar_segformer.continuity import (UNKNOWN, Settings, alignment, labels, pair_metrics,
                        probabilities, spatial, temporal, warp_history)


def distribution(h=9, w=13, cls=0, confidence=0.97):
    p = np.full((h, w, 4), (1-confidence)/3, np.float32)
    p[..., cls] = confidence
    return p


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((9, 13, 3), 100, np.uint8)
        self.zero_flow = np.zeros((9, 13, 2), np.float32)

    def test_constant_and_disabled_spatial(self):
        p = distribution(confidence=0.6)
        np.testing.assert_allclose(spatial(p, self.rgb), p, atol=1e-7)
        np.testing.assert_array_equal(spatial(p, self.rgb, Settings(spatial_strength=0)), p)

    def test_weak_island_uses_same_region_evidence(self):
        p = distribution(confidence=0.88)
        p[4, 6] = [0.45, 0.01, 0.53, 0.01]
        q = spatial(p, self.rgb)
        self.assertEqual(labels(q)[4, 6], 0)
        probabilities(q)
        self.assertEqual(labels(p)[4, 6], 2)  # Input is immutable.

    def test_rgb_boundary_prevents_weak_island_merge(self):
        p = distribution(confidence=0.88)
        p[4, 6] = [0.45, 0.01, 0.53, 0.01]
        rgb = self.rgb.copy(); rgb[4, 6] = 255
        self.assertEqual(labels(spatial(p, rgb))[4, 6], 2)

    def test_thin_road_is_preserved(self):
        p = distribution(); p[:, 6] = [0.01, 0.97, 0.01, 0.01]
        np.testing.assert_array_equal(spatial(p, self.rgb), p)

    def test_unknown_does_not_change_or_vote(self):
        p = distribution(confidence=0.6)
        p[4, 6] = 0.25
        q = spatial(p, self.rgb)
        np.testing.assert_array_equal(q[4, 6], p[4, 6])
        np.testing.assert_allclose(q[4, 5], p[4, 5], atol=1e-7)
        self.assertEqual(labels(q)[4, 6], UNKNOWN)

    def test_backward_flow_sign_and_boundary(self):
        previous = distribution(); previous[:, 3:6] = [0.01, 0.97, 0.01, 0.01]
        backward = self.zero_flow.copy(); backward[..., 0] = -2
        forward = -backward
        warped, valid = warp_history(previous, alignment(backward, forward))
        self.assertFalse(valid[:, :2].any())
        self.assertTrue(valid[:, 2:].all())
        np.testing.assert_array_equal(warped[:, 2:], previous[:, :-2])
        self.assertTrue((warped[:, 5:8].argmax(-1) == 1).all())

    def test_nonfinite_and_inconsistent_flow_rejected(self):
        b, f = self.zero_flow.copy(), self.zero_flow.copy()
        b[2, 2, 0] = np.nan
        f[3, 3, 0] = np.inf
        f[4, 4, 0] = 20
        _, _, valid = alignment(b, f)
        self.assertFalse(valid[2, 2]); self.assertFalse(valid[3, 3])
        self.assertFalse(valid[4, 4]); self.assertTrue(valid[5, 5])

    def test_fractional_unknown_support_is_rejected(self):
        p = distribution(); p[:, 5] = 0.25
        b = self.zero_flow.copy(); b[..., 0] = -0.5
        _, valid = warp_history(p, alignment(b, -b))
        self.assertFalse(valid[:, 5:7].any())

    def test_interpolation_becoming_unknown_cannot_vote(self):
        p = distribution()
        for c, (y, x) in enumerate(((3, 3), (3, 4), (4, 3), (4, 4))):
            p[y, x] = 0; p[y, x, c] = 1
        b = self.zero_flow.copy(); b[:] = 0.5
        warped, valid = warp_history(p, alignment(b, -b))
        np.testing.assert_allclose(warped[3, 3], 0.25)
        self.assertFalse(valid[3, 3])
        current = distribution(confidence=0.55)
        direct_history = (np.full_like(current, 0.25), np.ones(current.shape[:2], bool))
        np.testing.assert_array_equal(temporal(current, [direct_history]), current)

    def test_temporal_repairs_weak_class_but_preserves_current_confidence(self):
        p = distribution(); p[4, 6] = [0.45, 0.01, 0.53, 0.01]
        history = warp_history(distribution(), alignment(self.zero_flow, self.zero_flow))
        q = temporal(p, [history])
        self.assertEqual(labels(q)[4, 6], 0)
        changed = distribution(cls=2)
        np.testing.assert_array_equal(temporal(changed, [history]), changed)
        p[4, 6] = 0.25
        np.testing.assert_array_equal(temporal(p, [history])[4, 6], p[4, 6])

    def test_empty_disabled_and_invalid_history_fallback(self):
        p = distribution(confidence=0.6)
        np.testing.assert_array_equal(temporal(p, []), p)
        history = (np.full_like(p, np.nan), np.zeros(p.shape[:2], bool))
        np.testing.assert_array_equal(temporal(p, [history]), p)
        history = (distribution(cls=1), np.ones(p.shape[:2], bool))
        np.testing.assert_array_equal(temporal(p, [history], Settings(temporal_strength=0)), p)
        with self.assertRaises(ValueError):
            temporal(p, [history]*3)

    def test_unknown_transition_cannot_disappear_from_metric(self):
        a = labels(distribution()); b = a.copy(); b[4, 6] = UNKNOWN
        m = pair_metrics(b, a, alignment(self.zero_flow, self.zero_flow))
        self.assertEqual(m['flow_support_pixels'], a.size)
        self.assertEqual(m['changed_pixels_including_unknown'], 1)
        self.assertEqual(m['both_known_pixels'], a.size-1)

    def test_bad_probabilities_and_settings_rejected(self):
        p = distribution()
        for value in (p*2, p[..., :3], np.full_like(p, np.nan)):
            with self.assertRaises(ValueError): probabilities(value)
        with self.assertRaises(ValueError): Settings(color_sigma=0)
        with self.assertRaises(ValueError): Settings(temporal_strength=1.1)
        for threshold in (np.nan, -1, 2):
            with self.assertRaises(ValueError): labels(p, threshold)


if __name__ == '__main__':
    unittest.main(verbosity=2)
