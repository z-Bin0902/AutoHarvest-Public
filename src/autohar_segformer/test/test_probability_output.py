import unittest
import numpy as np
from autohar_segformer.images import ImageGeometry, restore_maps, restore_probabilities


class ProbabilityOutputTests(unittest.TestCase):
    def test_all_channels_share_exact_default_pixel_mapping(self):
        rng = np.random.default_rng(27)
        p = rng.random((12, 16, 4), dtype=np.float32)
        p /= p.sum(-1, keepdims=True)
        geometry = ImageGeometry(23, 35, 8, 13, 2, 1)
        ids, confidence = restore_maps(p.argmax(-1), p.max(-1), geometry, 0.0)
        full = restore_probabilities(p, geometry)
        np.testing.assert_array_equal(full.argmax(-1), ids)
        np.testing.assert_allclose(full.sum(-1), 1, atol=2e-7)

    def test_invalid_distribution_or_crop_rejected(self):
        p = np.full((4, 4, 4), .25, np.float32)
        valid = ImageGeometry(8, 8, 4, 4, 0, 0)
        with self.assertRaises(ValueError): restore_probabilities(p*2, valid)
        invalid = ImageGeometry(8, 8, 4, 4, 2, 0)
        with self.assertRaises(ValueError): restore_probabilities(p, invalid)


if __name__ == '__main__':
    unittest.main(verbosity=2)
