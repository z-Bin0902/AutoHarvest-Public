import importlib.util
from pathlib import Path

import pytest
import yaml


PACKAGE_ROOT = Path(__file__).parents[1]


def _load_launch_module():
    path = PACKAGE_ROOT / 'launch' / 'ct020_lidar_live_view.launch.py'
    spec = importlib.util.spec_from_file_location(
        'ct020_lidar_live_view_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _load_launch_module()


def test_installed_live_view_resources_are_present():
    share = Path(LAUNCH.get_package_share_directory(
        'hikrobot_ct020_driver'))
    for relative in (
            'launch/ct020_lidar_live_view.launch.py',
            'rviz/ct020_lidar_live_view.rviz'):
        assert (share / relative).is_file(), relative


def test_launch_description_can_be_constructed():
    assert LAUNCH.generate_launch_description() is not None


def test_live_view_source_is_subscriber_only():
    source = (PACKAGE_ROOT / 'launch'
              / 'ct020_lidar_live_view.launch.py').read_text()
    for forbidden in (
            'ExecuteProcess', 'ComposableNode', 'SetEnvironmentVariable',
            'ct020_driver_node', 'ct020_gpio_trigger_node', 'seyond_node',
            'static_transform_publisher', 'robot_state_publisher',
            "'ros2', 'bag'", "'use_sim_time': True"):
        assert forbidden not in source
    assert "package='rviz2'" in source
    assert "'use_sim_time': False" in source


def test_live_view_requires_explicit_load_acknowledgement(monkeypatch):
    values = {
        'acknowledge_capture_load': 'false',
    }

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    with pytest.raises(RuntimeError, match='DDS subscriber'):
        LAUNCH._setup(object())


def test_live_view_setup_starts_only_rviz(monkeypatch):
    values = {
        'acknowledge_capture_load': 'true',
    }
    nodes = []

    class FakeConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, _context):
            return values[self.name]

    def fake_node(**kwargs):
        nodes.append(kwargs)
        return 'rviz'

    monkeypatch.setattr(LAUNCH, 'LaunchConfiguration', FakeConfiguration)
    monkeypatch.setattr(LAUNCH, 'Node', fake_node)
    actions = LAUNCH._setup(object())
    assert actions[-1] == 'rviz'
    assert len(nodes) == 1
    assert nodes[0]['package'] == 'rviz2'
    assert nodes[0]['parameters'] == [{'use_sim_time': False}]


def test_rviz_config_uses_shallow_best_effort_raw_topics():
    path = PACKAGE_ROOT / 'rviz' / 'ct020_lidar_live_view.rviz'
    config = yaml.safe_load(path.read_text())
    manager = config['Visualization Manager']
    assert manager['Global Options']['Fixed Frame'] == 'lidar_link'
    assert manager['Global Options']['Frame Rate'] <= 10
    displays = manager['Displays']
    assert {item['Class'] for item in displays} == {
        'rviz_default_plugins/Grid',
        'rviz_default_plugins/PointCloud2',
        'rviz_default_plugins/Image',
    }
    cloud = next(item for item in displays
                 if item.get('Class') == 'rviz_default_plugins/PointCloud2')
    image = next(item for item in displays
                 if item.get('Class') == 'rviz_default_plugins/Image')
    assert cloud['Topic']['Value'] == '/iv_points'
    assert image['Topic']['Value'] == '/camera/image_raw'
    for display in (cloud, image):
        assert display['Topic']['Depth'] == 1
        assert display['Topic']['History Policy'] == 'Keep Last'
        assert display['Topic']['Reliability Policy'] == 'Best Effort'
        assert display['Topic']['Durability Policy'] == 'Volatile'
    assert cloud['Decay Time'] == 0
    assert cloud['Autocompute Intensity Bounds'] is False
    assert cloud['Topic']['Filter size'] == 1
    assert cloud['Selectable'] is False
    assert cloud['Use Fixed Frame'] is True
    tools = {item['Class'] for item in manager['Tools']}
    assert tools == {
        'rviz_default_plugins/Interact',
        'rviz_default_plugins/MoveCamera',
        'rviz_default_plugins/Select',
        'rviz_default_plugins/FocusCamera',
        'rviz_default_plugins/Measure',
    }
