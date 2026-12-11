import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from pkg_harvester_c8_control.description import build_description, STATE_NAMES

PACKAGE = Path(__file__).resolve().parents[1]
DESCRIPTION = PACKAGE.parent / 'pkg_harvester_description'


def test_overlay_preserves_existing_model_and_uses_its_gauge():
    config = yaml.safe_load((PACKAGE / 'config/c8.yaml').read_text())
    original = (DESCRIPTION / 'urdf/harvester_tracked.urdf').read_bytes()
    root = ET.fromstring(build_description(DESCRIPTION, config))
    control = root.find('ros2_control')
    params = {p.get('name'): p.text for p in control.findall('hardware/param')}
    geometry = json.loads((DESCRIPTION / 'config/tracked_measured.json').read_text())['planning']
    assert float(params['track_gauge']) == geometry['geometric_track_gauge_m'] == 1.68
    assert float(params['min_turning_radius']) == geometry['minimum_left_radius_m']
    assert params['forward_speeds'] == params['reverse_speeds'] == '0.0,2.5'
    assert params['dry_run'] == 'true'
    assert params['calibration_confirmed'] == 'false'
    assert len(control.findall('joint')) == 2
    assert not control.findall('joint/state_interface')
    assert [p.get('name') for p in control.findall('gpio/state_interface')] == list(STATE_NAMES)
    assert control.find('gpio/command_interface').get('name') == 'sequence'
    for child in ET.fromstring(original):
        matching = root.find(f"{child.tag}[@name='{child.get('name')}']")
        assert matching is not None
        assert ET.tostring(child) == ET.tostring(matching)
    assert (DESCRIPTION / 'urdf/harvester_tracked.urdf').read_bytes() == original


def test_plugins_configs_launch_and_python_are_consistent():
    hardware = ET.parse(PACKAGE / 'hardware_plugins.xml').find('class')
    controller = ET.parse(PACKAGE / 'controller_plugins.xml').find('class')
    config = yaml.safe_load((PACKAGE / 'config/controllers.yaml').read_text())
    assert hardware.get('name') == 'pkg_harvester_c8_control/C8System'
    assert controller.get('name') == config['controller_manager']['ros__parameters']['c8_track_controller']['type']
    assert config['controller_manager']['ros__parameters']['update_rate'] == 50
    for source in PACKAGE.rglob('*.py'):
        ast.parse(source.read_text(encoding='utf-8'))
    manifest = ET.parse(PACKAGE / 'package.xml')
    assert manifest.findtext('name') == 'pkg_harvester_c8_control'


def test_physical_launch_refuses_keyboard_preview_domain_before_touching_can(monkeypatch):
    import importlib.util
    import pytest
    from launch import LaunchContext
    from pkg_harvester_c8_control.description import KEYBOARD_PREVIEW_DOMAIN

    spec = importlib.util.spec_from_file_location('c8_launch', PACKAGE/'launch/c8_control.launch.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setenv('ROS_DOMAIN_ID', KEYBOARD_PREVIEW_DOMAIN)
    monkeypatch.setattr(launcher, 'prepare_can0', lambda: pytest.fail('must not access physical CAN'))
    context = LaunchContext()
    context.launch_configurations.update(config=str(PACKAGE/'config/c8.yaml'), dry_run='false', feedback_only='false')
    with pytest.raises(RuntimeError, match='preview domain'):
        launcher.setup(context)
