import os

import pytest
from sensor_msgs.msg import CameraInfo

from hikrobot_ct020_driver import camera_info


def _calibration_message():
    msg = CameraInfo()
    msg.width = 1624
    msg.height = 1240
    msg.distortion_model = 'plumb_bob'
    msg.d = [-0.12, 0.03, 0.001, -0.002, 0.0]
    msg.k = [900.0, 0.0, 812.0, 0.0, 901.0, 620.0, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [
        900.0, 0.0, 812.0, 0.0,
        0.0, 901.0, 620.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ]
    return msg


def test_save_load_round_trip(tmp_path):
    path = tmp_path / 'camera_info' / 'ct020.yaml'
    source = _calibration_message()

    camera_info.save(str(path), 'ct020', source)
    loaded = camera_info.load(str(path))

    assert loaded['camera_name'] == 'ct020'
    assert loaded['width'] == source.width
    assert loaded['height'] == source.height
    assert loaded['distortion_model'] == source.distortion_model
    assert loaded['d'] == pytest.approx(source.d)
    assert loaded['k'] == pytest.approx(source.k)
    assert loaded['r'] == pytest.approx(source.r)
    assert loaded['p'] == pytest.approx(source.p)
    assert not os.path.exists(str(path) + '.tmp')


def test_default_url_expansion(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_HOME', str(tmp_path))
    resolved = camera_info.resolve_url(camera_info.DEFAULT_URL, 'ct020')
    assert resolved == str(tmp_path / 'camera_info' / 'ct020.yaml')


def test_invalid_matrix_is_rejected(tmp_path):
    path = tmp_path / 'bad.yaml'
    path.write_text(
        'image_width: 1624\n'
        'image_height: 1240\n'
        'camera_matrix: {data: [1, 2]}\n'
        'rectification_matrix: {data: [1, 0, 0, 0, 1, 0, 0, 0, 1]}\n'
        'projection_matrix: {data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]}\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='camera_matrix'):
        camera_info.load(str(path))
