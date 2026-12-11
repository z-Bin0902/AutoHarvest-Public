import copy
import json

import numpy as np
from PIL import Image
import pytest

from autohar_segformer.agriculture import (
    UNKNOWN, TAXONOMY, annotation_mask, confusion, scores, sha256,
    write_json, load_manifest, import_annotations, evaluate)


def fixture(tmp_path):
    image = tmp_path / "source.png"
    Image.fromarray(np.zeros((8, 10, 3), dtype=np.uint8)).save(image)
    sample = dict(id="one", image="source.png", image_sha256=sha256(image),
                  width=10, height=8, split="development", used_for_development=True,
                  annotation_status="pending", session_id="session",
                  scene_group="scene", time_block_s=[0, 10])
    data = dict(taxonomy_id=TAXONOMY, unknown_id=UNKNOWN, samples=[sample])
    path = tmp_path / "manifest.json"
    write_json(path, data)
    annotation = dict(sample_id="one", image_sha256=sample["image_sha256"],
                      taxonomy_id=TAXONOMY, source="human_polygons",
                      reviewed=True, reviewer="test fixture",
                      polygons=[dict(label=0, points=[[1, 1], [4, 1], [4, 4], [1, 4]])])
    return path, data, sample, annotation


def test_unknown_predictions_are_false_negatives_and_unlabelled_truth_ignored():
    truth = np.array([[0, 0, 1, UNKNOWN]], dtype=np.uint16)
    pred = np.array([[0, UNKNOWN, 0, 2]], dtype=np.uint16)
    result = scores(confusion(truth, pred))
    assert result["reviewed_pixels"] == 3
    assert result["per_class"][0]["iou"] == pytest.approx(1/3)
    assert result["per_class"][1]["iou"] == 0
    assert result["known_prediction_coverage"] == pytest.approx(2/3)
    assert result["unknown_prediction_pixels"] == 1


def test_no_ground_truth_cannot_produce_accuracy():
    unknown = np.full((2, 3), UNKNOWN, dtype=np.uint16)
    with pytest.raises(ValueError, match="no reviewed"):
        scores(confusion(unknown, unknown))


@pytest.mark.parametrize("pred", [np.array([[150]]), np.array([[255]]),
                                  np.array([[0.0]]), np.zeros((1, 1, 3), dtype=np.uint8)])
def test_native_model_labels_or_rgb_are_not_agriculture_masks(pred):
    with pytest.raises(ValueError):
        confusion(np.zeros((1, 1), dtype=np.uint16), pred)


def test_polygon_zero_is_rice_and_erase_is_unknown(tmp_path):
    _, _, sample, a = fixture(tmp_path)
    a["polygons"].append(dict(label=UNKNOWN, points=[[2, 2], [3, 2], [3, 3], [2, 3]]))
    mask = annotation_mask(a, sample)
    assert mask.dtype == np.uint16
    assert mask[1, 1] == 0
    assert mask[2, 2] == UNKNOWN and mask[0, 0] == UNKNOWN


@pytest.mark.parametrize("change", [
    {"reviewed": False}, {"reviewer": ""}, {"source": "prediction"},
    {"image_sha256": "wrong"}, {"sample_id": "wrong"}, {"taxonomy_id": "ADE20K"},
    {"polygons": []}, {"polygons": [{"label": 0, "points": [[-1, 0], [2, 0], [0, 2]]}]},
])
def test_unreviewed_wrong_identity_or_empty_annotation_rejected(tmp_path, change):
    _, _, sample, a = fixture(tmp_path)
    a.update(change)
    with pytest.raises(ValueError):
        annotation_mask(a, sample)


def test_diagnostic_scenes_cannot_be_relabelled_as_holdout(tmp_path):
    path, data, _, _ = fixture(tmp_path)
    data["samples"][0]["split"] = "test"
    write_json(path, data)
    with pytest.raises(ValueError, match="diagnostic"):
        load_manifest(path)


def test_nearby_time_blocks_cannot_cross_splits(tmp_path):
    path, data, sample, _ = fixture(tmp_path)
    sample["used_for_development"] = False
    sample["split"] = "train"
    other = copy.deepcopy(sample)
    other.update(id="two", split="validation", scene_group="second", time_block_s=[30, 40])
    image = tmp_path / "other.png"
    Image.fromarray(np.ones((8, 10, 3), dtype=np.uint8)).save(image)
    other.update(image="other.png", image_sha256=sha256(image))
    data["samples"].append(other)
    write_json(path, data)
    with pytest.raises(ValueError, match="60 seconds"):
        load_manifest(path)


def test_import_audit_evaluation_and_mask_tamper(tmp_path):
    path, _, sample, a = fixture(tmp_path)
    annotation = tmp_path / "annotation.json"
    write_json(annotation, a)
    output = tmp_path / "review"
    report = import_annotations(path, annotation, output)
    assert report["splits"]["development"]["reviewed"] == 1
    assert report["format_ready_for_training"] is False
    prediction = tmp_path / "prediction.png"
    Image.fromarray(np.full((8, 10), UNKNOWN, dtype=np.uint16)).save(prediction)
    write_json(tmp_path / "predictions.json", dict(taxonomy_id=TAXONOMY, model_version="synthetic-test",
        samples=[dict(id="one", image_sha256=sample["image_sha256"], labels="prediction.png")]))
    result = evaluate(output / "manifest.json", tmp_path / "predictions.json", "development")
    assert result["per_class"][0]["iou"] == 0
    assert result["independent_holdout"] is False
    assert result["known_prediction_coverage"] == 0
    Image.fromarray(np.ones((8, 10), dtype=np.uint16)).save(output / "one.png")
    with pytest.raises(ValueError, match="mask hash"):
        load_manifest(output / "manifest.json")


def test_pending_real_data_cannot_be_evaluated(tmp_path):
    path, _, _, _ = fixture(tmp_path)
    write_json(tmp_path / "pred.json", dict(taxonomy_id=TAXONOMY, model_version="test", samples=[]))
    with pytest.raises(ValueError, match="reviewed samples"):
        evaluate(path, tmp_path / "pred.json", "development")

def test_development_samples_may_later_be_training_but_not_holdout(tmp_path):
    path, data, _, _ = fixture(tmp_path)
    data["samples"][0]["split"] = "train"
    write_json(path, data)
    _, report = load_manifest(path)
    assert report["splits"]["train"]["samples"] == 1
    assert report["format_ready_for_training"] is False

def test_nonzero_area_self_crossing_is_rejected(tmp_path):
    _, _, sample, a = fixture(tmp_path)
    a["polygons"] = [dict(label=2, points=[[1,1],[6,6],[1,5],[6,1],[6,7],[1,7]])]
    with pytest.raises(ValueError, match="self-intersecting"):
        annotation_mask(a, sample)


def test_explicit_polygon_closure_is_allowed(tmp_path):
    _, _, sample, a = fixture(tmp_path)
    a["polygons"][0]["points"].append(a["polygons"][0]["points"][0])
    assert annotation_mask(a, sample)[2,2] == 0