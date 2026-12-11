from types import SimpleNamespace
import numpy as np
import pytest
from autohar_segformer.images import (
    decode_rgb, letterbox, restore_maps, render, palette, UNKNOWN_ID)


def test_bgr_with_row_padding_preserves_rgb_pixels():
    message = SimpleNamespace(encoding="bgr8", height=2, width=2, step=8,
        data=bytes([0, 0, 255, 0, 255, 0, 99, 99,
                    255, 0, 0, 255, 255, 255, 88, 88]))
    result = decode_rgb(message)
    assert result.tolist() == [[[255, 0, 0], [0, 255, 0]],
                               [[0, 0, 255], [255, 255, 255]]]
    assert result.flags.c_contiguous


@pytest.mark.parametrize("encoding,step,data", [
    ("bayer_gbrg8", 2, b"1234"), ("rgb8", 5, b"1234567890"),
    ("rgb8", 6, b"12345678901")])
def test_invalid_camera_layout_is_rejected(encoding, step, data):
    with pytest.raises(ValueError):
        decode_rgb(SimpleNamespace(encoding=encoding, height=2, width=2, step=step, data=data))


def test_nonsquare_geometry_removes_padding_and_preserves_border_location():
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    canvas, geometry = letterbox(rgb, 8, 8)
    assert canvas.shape == (8, 8, 3)
    assert (geometry.top, geometry.left, geometry.resized_h, geometry.resized_w) == (2, 0, 4, 8)
    labels = np.full((8, 8), 99, dtype=np.int64)
    scores = np.full((8, 8), 0.01, dtype=np.float32)
    labels[2:6, :4], labels[2:6, 4:] = 0, 2
    scores[2:6, :4], scores[2:6, 4:] = 0.8, 0.9
    restored, confidence = restore_maps(labels, scores, geometry, 0.5)
    assert restored.tolist() == [[0, 0, 2, 2], [0, 0, 2, 2]]
    np.testing.assert_allclose(confidence, [[.8, .8, .9, .9]] * 2)
    assert restored.dtype == np.uint16


def test_unknown_does_not_collide_with_valid_class_zero():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    _, geometry = letterbox(rgb, 2, 2)
    labels, scores = restore_maps(
        np.zeros((2, 2), dtype=np.int64),
        np.array([[.9, .1], [np.nan, .5]], dtype=np.float32), geometry, .5)
    assert labels.tolist() == [[0, UNKNOWN_ID], [UNKNOWN_ID, 0]]
    assert np.isfinite(scores).all()


def test_unknown_overlay_leaves_original_pixels_unchanged():
    rgb = np.full((1, 2, 3), 100, dtype=np.uint8)
    labels = np.array([[0, UNKNOWN_ID]], dtype=np.uint16)
    colored, overlay = render(rgb, labels, palette(2), .5)
    np.testing.assert_array_equal(overlay[0, 1], rgb[0, 1])
    assert not np.array_equal(overlay[0, 0], rgb[0, 0])
    np.testing.assert_array_equal(colored[0, 1], [0, 0, 0])


def test_invalid_threshold_and_overlay_alpha_are_rejected():
    _, g = letterbox(np.zeros((1, 1, 3), dtype=np.uint8), 1, 1)
    with pytest.raises(ValueError):
        restore_maps(np.zeros((1, 1)), np.ones((1, 1)), g, float("nan"))
    with pytest.raises(ValueError):
        render(np.zeros((1, 1, 3), dtype=np.uint8), np.zeros((1, 1), dtype=np.uint16),
               palette(1), 1.1)


def test_ct020_gbrg_decoding_has_correct_rgb_order_and_strips_row_padding():
    # Physical GBRG mosaic: G B / R G, deliberately distinct R and B values.
    mosaic = np.full((8, 12), 231, dtype=np.uint8)
    mosaic[:, :8] = 100
    mosaic[0::2, 1:8:2] = 20
    mosaic[1::2, 0:8:2] = 200
    result = decode_rgb(SimpleNamespace(encoding="bayer_gbrg8", height=8, width=8,
                                       step=12, data=mosaic.tobytes()))
    assert result.shape == (8, 8, 3)
    np.testing.assert_array_equal(result[2:6, 2:6], np.tile([200, 100, 20], (4, 4, 1)))


def test_unsupported_mono_is_not_misread_as_bayer():
    with pytest.raises(ValueError):
        decode_rgb(SimpleNamespace(encoding="mono8", height=4, width=4,
                                   step=4, data=bytes(16)))
