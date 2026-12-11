"""One-command vehicle teleop: physical CAN only with a calibrated C8 config; nothing starts otherwise."""
import subprocess

from pkg_harvester_walk_runtime import vehicle_teleop as vt


def test_only_a_calibrated_can0_config_may_drive_the_tracks(tmp_path):
    path = tmp_path / 'c8.yaml'
    assert not vt.calibrated(path)[0]
    path.write_text('can_interface: can0\ncalibration_confirmed: false\n')
    assert not vt.calibrated(path)[0]
    path.write_text('can_interface: vcan0\ncalibration_confirmed: true\n')
    assert not vt.calibrated(path)[0]
    path.write_text('can_interface: can0\ncalibration_confirmed: true\n')
    assert vt.calibrated(path) == (True, '')


def test_uncalibrated_physical_request_starts_nothing(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('nothing may be started or configured: %s' % (args,))
    monkeypatch.setattr(vt, 'c8_mode', lambda timeout, started=(): None)
    monkeypatch.setattr(vt, 'workspace', lambda: tmp_path)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setattr(subprocess, 'call', forbidden)
    (tmp_path / 'c8.yaml').write_text('can_interface: can0\ncalibration_confirmed: false\n')
    assert vt.main(['--config', str(tmp_path / 'c8.yaml')]) == 2


def test_preview_refuses_physical_or_ambiguous_controller(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('must not spawn a command publisher')
    monkeypatch.setattr(vt,'workspace',lambda:tmp_path)
    monkeypatch.setattr(subprocess,'Popen',forbidden)
    monkeypatch.setenv('ROS_DOMAIN_ID','0')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY','0')
    for mode in ('physical','ambiguous','incomplete'):
        monkeypatch.setattr(vt,'c8_mode',lambda timeout:mode)
        assert vt.main(['--preview'])==2
        assert vt.os.environ['ROS_DOMAIN_ID']==vt.PREVIEW_DOMAIN
        assert vt.os.environ['ROS_LOCALHOST_ONLY']=='1'


def test_physical_attach_still_requires_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(vt,'workspace',lambda:tmp_path)
    monkeypatch.setattr(vt,'c8_mode',lambda timeout:'physical')
    assert vt.main(['--config',str(tmp_path/'missing.yaml')])==2
