import copy
import random
import numpy as np
import pytest
from autohar_segformer.finetune import prepare_pair, validate_selection
from autohar_segformer.agriculture import UNKNOWN


def test_class_zero_unknown_and_padding_remain_distinct():
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    mask = np.array([[0, 1, 2, 3], [UNKNOWN, 0, 1, 2]], dtype=np.uint16)
    original = mask.copy()
    _, target = prepare_pair(rgb, mask, 8, (124, 116, 104))
    assert np.all(target[:2] == 255) and np.all(target[6:] == 255)
    assert target[2:4, :2].tolist() == [[0, 0], [0, 0]]
    assert np.all(target[4:6, :2] == 255)
    assert set(np.unique(target)) == {0, 1, 2, 3, 255}
    np.testing.assert_array_equal(mask, original)


def test_augmentation_does_not_mutate_human_sources_or_create_class_ids():
    rgb = np.arange(8*16*3, dtype=np.uint16).reshape(8,16,3).astype(np.uint8)
    mask = np.tile(np.array([0,1,2,3,UNKNOWN,UNKNOWN,0,1]*2, np.uint16), (8,1))
    before_rgb, before_mask = rgb.copy(), mask.copy()
    canvas, target = prepare_pair(rgb, mask, 32, (124,116,104), random.Random(17))
    assert canvas.shape == (32,32,3)
    assert set(np.unique(target)) <= {0,1,2,3,255}
    np.testing.assert_array_equal(rgb, before_rgb)
    np.testing.assert_array_equal(mask, before_mask)


def test_unreviewed_and_heldout_labels_cannot_enter_training():
    data = {"samples": [
        {"id": "a", "split": "train", "annotation_status": "human_reviewed"},
        {"id": "b", "split": "validation", "annotation_status": "human_reviewed"}]}
    plan = {"train_ids": ["a"], "check_ids": ["b"]}
    assert set(validate_selection(data, plan)) == {"a", "b"}
    with pytest.raises(ValueError):
        validate_selection(data, {"train_ids": ["b"], "check_ids": ["a"]})
    with pytest.raises(ValueError):
        validate_selection(data, {"train_ids": ["a"], "check_ids": ["a"]})
    pending = copy.deepcopy(data)
    pending["samples"][0]["annotation_status"] = "pending"
    with pytest.raises(ValueError):
        validate_selection(pending, plan)


def test_all_unknown_cannot_silently_make_nan_training_loss():
    with pytest.raises(ValueError, match="no labelled"):
        prepare_pair(np.zeros((4,4,3), np.uint8), np.full((4,4), UNKNOWN, np.uint16),
                     32, (124,116,104))


def test_dark_brightness_changes_pixels_but_preserves_supervision():
    class FixedRng:
        def random(self):
            return 1.0
        def uniform(self, low, high):
            return low
    rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
    mask = np.tile(np.array([0, 1, 2, UNKNOWN], dtype=np.uint16), (4, 1))
    standard, labels = prepare_pair(rgb, mask, 4, (0, 0, 0), FixedRng())
    dark, dark_labels = prepare_pair(rgb, mask, 4, (0, 0, 0), FixedRng(), (.5, 1.15))
    assert np.all(standard == 85) and np.all(dark == 50)
    np.testing.assert_array_equal(labels, dark_labels)
    assert set(np.unique(dark_labels)) == {0, 1, 2, 255}
    assert np.all(rgb == 100)
