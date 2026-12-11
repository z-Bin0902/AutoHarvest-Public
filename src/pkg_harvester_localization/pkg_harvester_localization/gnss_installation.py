"""Dual-antenna installation -> GNSS heading constant and position lever arm.

User convention (2026-10-30/31): receiver heading = vehicle heading + X (compass, clockwise from north).
The receiver reports the baseline main -> secondary and the MAIN antenna position.
  standard: main antenna left; main -> secondary = vehicle heading rotated 90 deg clockwise -> X = 90
  swapped:  main antenna right (recordings up to 2026-10-30; verified on 20261008: X = 268.9 deg) -> X = 270
Consumers use heading = (raw - offset) % 360 and ENU yaw = pi - heading, hence offset = X - 90.

A config selects a profile with ``gnss_antenna_installation``; the environment variable
AUTOHAR_GNSS_INSTALLATION overrides it (replay tools set it per recording). The derived values replace
``gnss_heading_offset_deg``, ``imu_to_left_antenna_m`` (historical key name: the lever arm to the antenna
whose position the receiver reports) and ``fusion.lever_arm_imu_to_left_antenna_m``.
"""
import datetime
import os

RELATION_DEG = {'standard': 90., 'swapped': 270.}
# Antennas were reinstalled to the standard layout after the 2026-10-30 field day.
REINSTALLED_UTC = datetime.datetime(2026, 10, 31, tzinfo=datetime.timezone.utc)
ENV = 'AUTOHAR_GNSS_INSTALLATION'


def offset_deg(installation):
    return (RELATION_DEG[installation] - 90.) % 360.


def for_recording(start_ns):
    """Installation in force when a recording started (sessions before the reinstall are swapped)."""
    return 'swapped' if int(start_ns) < int(REINSTALLED_UTC.timestamp()) * 10**9 else 'standard'


def resolve(config, installation=None):
    installation = installation or os.environ.get(ENV) or config.get('gnss_antenna_installation')
    if not installation:
        return config
    profiles = config.get('gnss_installation_profiles')
    if profiles is None:
        # Older working copies and semantic-map run templates predate installation profiles.
        from pathlib import Path
        from ament_index_python.packages import get_package_share_directory
        import yaml
        reference = Path(get_package_share_directory('pkg_harvester_localization')) / 'config/harvest_navigation.yaml'
        profiles = yaml.safe_load(reference.read_text())['gnss_installation_profiles']
    if installation not in RELATION_DEG or installation not in profiles:
        raise ValueError('Unknown GNSS antenna installation %r (configured: %s)' % (installation, sorted(profiles)))
    profile = profiles[installation]
    if float(profile.get('heading_relation_deg', RELATION_DEG[installation])) != RELATION_DEG[installation]:
        raise ValueError('GNSS profile %s: heading relation must be %g deg' % (installation, RELATION_DEG[installation]))
    arm = [float(v) for v in profile['imu_to_position_antenna_m']]
    if len(arm) != 3:
        raise ValueError('GNSS profile %s needs a 3-component IMU -> position antenna lever arm' % installation)
    config = dict(config)
    config['gnss_antenna_installation'] = installation
    config['gnss_heading_offset_deg'] = offset_deg(installation)
    config['imu_to_left_antenna_m'] = arm
    if isinstance(config.get('fusion'), dict) and 'lever_arm_imu_to_left_antenna_m' in config['fusion']:
        config['fusion'] = dict(config['fusion'], lever_arm_imu_to_left_antenna_m=arm)
    return config
