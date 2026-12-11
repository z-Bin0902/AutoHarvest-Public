from pathlib import Path
import xml.etree.ElementTree as ElementTree


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_node_uses_bounded_configurable_path_history():
    source = (PACKAGE_ROOT / 'autohar_gnss_nav_visualizer' /
              'gnss_nav_visualizer.py').read_text(encoding='utf-8')
    assert "declare_parameter('max_path_points', 5000)" in source
    assert 'deque(maxlen=self.max_path_points)' in source
    assert "'/gnss/nav'" in source
    assert "'/gnss/path'" in source
    assert "'/gnss/current_point'" in source


def test_package_has_one_runtime_node_and_required_dependencies():
    setup_source = (PACKAGE_ROOT / 'setup.py').read_text(encoding='utf-8')
    assert setup_source.count('gnss_nav_visualizer:main') == 1
    package = ElementTree.parse(PACKAGE_ROOT / 'package.xml').getroot()
    dependencies = {
        element.text for element in package.findall('depend')}
    assert {
        'rclpy',
        'autohar_data_capture_interfaces',
        'geometry_msgs',
        'nav_msgs',
        'visualization_msgs',
    } <= dependencies


def test_no_hardware_or_capture_process_is_referenced():
    source = (PACKAGE_ROOT / 'autohar_gnss_nav_visualizer' /
              'gnss_nav_visualizer.py').read_text(encoding='utf-8')
    for forbidden in ('serial', 'gpio', 'ros2 bag', 'ct020_driver_node'):
        assert forbidden not in source.lower()
