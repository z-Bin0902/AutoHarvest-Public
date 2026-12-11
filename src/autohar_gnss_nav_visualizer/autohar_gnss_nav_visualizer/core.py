"""ROS-independent validation and WGS84-to-local-ENU helpers."""

import math


WGS84_A_M = 6378137.0
WGS84_E2 = 6.69437999014e-3
FINITE_FIELDS = (
    'longitude_deg',
    'latitude_deg',
    'ellipsoid_height_m',
    'velocity_east_mps',
    'velocity_north_mps',
    'velocity_up_mps',
    'pdop',
    'hdop',
    'ground_speed_mps',
    'heading_deg',
)


def nav_sample_is_valid(values):
    """Return whether a decoded GnssNav sample is safe to plot."""
    try:
        if values['source_time_valid'] is not True:
            return False
        if int(values['stamp_ns']) <= 0:
            return False
        if int(values['position_type']) == 0:
            return False
        if int(values['satellites_used']) <= 0:
            return False
        if int(values['position_frequency_hz']) <= 0:
            return False
        if str(values['antenna_setup']) != 'dual_antenna':
            return False
        numeric = {name: float(values[name]) for name in FINITE_FIELDS}
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(value) for value in numeric.values()):
        return False
    if not -90.0 <= numeric['latitude_deg'] <= 90.0:
        return False
    if not -180.0 <= numeric['longitude_deg'] <= 180.0:
        return False
    if not 0.0 <= numeric['heading_deg'] < 360.0:
        return False
    if numeric['pdop'] < 0.0 or numeric['hdop'] < 0.0:
        return False
    return True


def geodetic_to_ecef(latitude_deg, longitude_deg, height_m):
    """Convert WGS84 geodetic coordinates to ECEF metres."""
    latitude = math.radians(float(latitude_deg))
    longitude = math.radians(float(longitude_deg))
    height = float(height_m)
    sin_lat = math.sin(latitude)
    cos_lat = math.cos(latitude)
    sin_lon = math.sin(longitude)
    cos_lon = math.cos(longitude)
    prime_vertical = WGS84_A_M / math.sqrt(
        1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (prime_vertical + height) * cos_lat * cos_lon
    y = (prime_vertical + height) * cos_lat * sin_lon
    z = (prime_vertical * (1.0 - WGS84_E2) + height) * sin_lat
    return x, y, z


def geodetic_to_local_enu(latitude_deg, longitude_deg, height_m, origin):
    """Convert WGS84 geodetic coordinates to ENU about ``origin``."""
    latitude0_deg, longitude0_deg, height0_m = origin
    x, y, z = geodetic_to_ecef(
        latitude_deg, longitude_deg, height_m)
    x0, y0, z0 = geodetic_to_ecef(
        latitude0_deg, longitude0_deg, height0_m)
    dx = x - x0
    dy = y - y0
    dz = z - z0
    latitude0 = math.radians(float(latitude0_deg))
    longitude0 = math.radians(float(longitude0_deg))
    sin_lat = math.sin(latitude0)
    cos_lat = math.cos(latitude0)
    sin_lon = math.sin(longitude0)
    cos_lon = math.cos(longitude0)
    east = -sin_lon * dx + cos_lon * dy
    north = (
        -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz)
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return east, north, up


def heading_to_ros_yaw(heading_deg):
    """Convert clockwise-from-north heading to ROS CCW-from-east yaw."""
    return math.radians(90.0 - float(heading_deg))
