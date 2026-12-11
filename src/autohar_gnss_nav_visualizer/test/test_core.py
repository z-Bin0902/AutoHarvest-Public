import math
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from autohar_gnss_nav_visualizer.core import (  # noqa: E402
    geodetic_to_local_enu,
    heading_to_ros_yaw,
    nav_sample_is_valid,
)


def _valid_sample():
    return {
        'source_time_valid': True,
        'stamp_ns': 1,
        'position_type': 4,
        'satellites_used': 20,
        'position_frequency_hz': 2,
        'antenna_setup': 'dual_antenna',
        'longitude_deg': 24.0,
        'latitude_deg': 12.0,
        'ellipsoid_height_m': 24.0,
        'velocity_east_mps': 0.0,
        'velocity_north_mps': 0.0,
        'velocity_up_mps': 0.0,
        'pdop': 1.2,
        'hdop': 0.8,
        'ground_speed_mps': 0.0,
        'heading_deg': 90.0,
    }


def test_valid_nav_sample_contract():
    assert nav_sample_is_valid(_valid_sample())


def test_invalid_nav_samples_are_rejected():
    for field, value in (
            ('source_time_valid', False),
            ('source_time_valid', 'false'),
            ('stamp_ns', 0),
            ('position_type', 0),
            ('satellites_used', 0),
            ('position_frequency_hz', 0),
            ('antenna_setup', 'single_antenna'),
            ('latitude_deg', 91.0),
            ('longitude_deg', -181.0),
            ('heading_deg', 360.0),
            ('pdop', -1.0),
            ('hdop', float('nan'))):
        sample = _valid_sample()
        sample[field] = value
        assert not nav_sample_is_valid(sample), field


def test_local_enu_origin_is_zero_and_axes_have_expected_signs():
    origin = (12.0, 24.0, 3.0)
    east, north, up = geodetic_to_local_enu(*origin, origin)
    assert abs(east) < 1e-6
    assert abs(north) < 1e-6
    assert abs(up) < 1e-6

    east, north, _ = geodetic_to_local_enu(
        origin[0], origin[1] + 0.0001, origin[2], origin)
    assert east > 5.0
    assert abs(north) < 0.1
    east, north, _ = geodetic_to_local_enu(
        origin[0] + 0.0001, origin[1], origin[2], origin)
    assert north > 5.0
    assert abs(east) < 0.1


def test_heading_converts_to_ros_yaw():
    assert heading_to_ros_yaw(90.0) == 0.0
    assert math.isclose(heading_to_ros_yaw(0.0), math.pi / 2.0)
