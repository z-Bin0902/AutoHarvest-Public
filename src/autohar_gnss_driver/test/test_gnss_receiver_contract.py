from pathlib import Path
import runpy
import sys


PACKAGE_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))
SOURCE = PACKAGE_ROOT / 'autohar_gnss_driver' / 'gnss_receiver_node.py'


def test_gnss_receiver_only_suppresses_publish_errors_during_shutdown():
    source = SOURCE.read_text(encoding='utf-8')
    assert 'rclpy_implementation as _rclpy' in source
    assert 'from rclpy.executors import ExternalShutdownException' in source
    assert 'except (KeyboardInterrupt, ExternalShutdownException):' in source
    assert source.count('except _rclpy.RCLError:') == 2
    shutdown_only = (
        'if self._stop.is_set() or not rclpy.ok():\n'
        '                    break\n'
        '                raise')
    assert source.count(shutdown_only) == 2


def test_gnss_receiver_module_imports_in_target_rclpy_environment():
    namespace = runpy.run_path(
        str(SOURCE), run_name='autohar_gnss_receiver_import_test')
    assert namespace['GnssReceiver'].__name__ == 'GnssReceiver'
