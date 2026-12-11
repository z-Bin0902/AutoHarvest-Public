#!/usr/bin/env python3
"""GNSS message parsing + frame conventions, SHARED by sim and real vehicle.

Pure python (no ROS imports) so it unit-tests anywhere (Windows dev box,
Jetson, CI). The real device is a dual-antenna GNSS at 10 Hz emitting, in the
SAME epoch (pair via GPS week/sow, not ROS receive time):

  $GPRMC,...      NMEA: filtered lat/lon, speed, TRACK angle (course over
                  ground from successive positions -- NOT vehicle heading;
                  meaningless when nearly static), mode indicator.
                  The lat/lon is ALREADY lever-arm compensated in-receiver to
                  the vehicle reference point == URDF `gps_link` (cabin_body
                  origin), NOT the antenna phase centre.
  #HEADINGA,...   NovAtel-style ASCII: dual-antenna TRUE heading in degrees,
                  CLOCKWISE from TRUE NORTH, direction main->aux antenna,
                  plus stddev, baseline length and solution type.
  $--GST          (to be enabled on the device) per-epoch position stddev;
                  field layout implemented per the NMEA standard, VALIDATE
                  against a real sample once available.

Heading convention (REP-103 ENU yaw, radians, CCW from East):

    yaw_enu = wrap(pi/2 - heading - baseline_yaw_in_base)

where baseline_yaw_in_base is the CCW angle of the main->aux baseline vector
in base_link relative to +x (vehicle forward). REAL RIG: the baseline is
vehicle-forward rotated 90 deg CLOCKWISE (points due EAST when the vehicle
faces north) -> baseline_yaw_in_base_deg = -90. Sign should be confirmed once
in the field with a parked vehicle of known orientation (or receiver
HEADINGOFFSET configured, in which case use 0 here).
"""

import datetime
import math

KNOTS_TO_MPS = 0.514444
GPS_EPOCH = datetime.datetime(1980, 1, 6, tzinfo=datetime.timezone.utc)
DEFAULT_LEAP_SECONDS = 18.0        # GPS-UTC offset, valid since 2017-01-01

# real rig install angle (main->aux vs vehicle +x, CCW positive)
RIG_BASELINE_YAW_IN_BASE_DEG = -90.0

# WGS-84
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


# --------------------------------------------------------------------------
# angle helpers
# --------------------------------------------------------------------------

def wrap_pi(a):
    """Wrap angle (rad) to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_360(a):
    """Wrap angle (deg) to [0, 360)."""
    return a % 360.0


def yaw_enu_from_heading(heading_deg, baseline_yaw_in_base_deg=0.0):
    """Device heading (deg, CW from true north, main->aux) -> base_link yaw
    in ENU (rad, CCW from East)."""
    return wrap_pi(math.radians(90.0 - heading_deg - baseline_yaw_in_base_deg))


def heading_from_yaw_enu(yaw_enu_rad, baseline_yaw_in_base_deg=0.0):
    """Inverse of yaw_enu_from_heading: base yaw (ENU rad) -> device-style
    heading (deg in [0, 360))."""
    return wrap_360(90.0 - math.degrees(yaw_enu_rad) - baseline_yaw_in_base_deg)


# --------------------------------------------------------------------------
# GPS time
# --------------------------------------------------------------------------

def gps_to_utc(week, sow, leap_seconds=DEFAULT_LEAP_SECONDS):
    """GPS week + seconds-of-week -> UTC datetime."""
    return GPS_EPOCH + datetime.timedelta(weeks=week, seconds=sow - leap_seconds)


# --------------------------------------------------------------------------
# NMEA ($GPRMC, $--GST)
# --------------------------------------------------------------------------

def nmea_checksum(body):
    """XOR of all chars between '$' and '*'."""
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return cs


def _nmea_split(line, kind):
    line = line.strip()
    if not line.startswith('$') or '*' not in line:
        raise ValueError(f'not an NMEA sentence: {line[:20]}...')
    body, cs_hex = line[1:].split('*', 1)
    if nmea_checksum(body) != int(cs_hex[:2], 16):
        raise ValueError(f'NMEA checksum mismatch '
                         f'(got {cs_hex[:2]}, want {nmea_checksum(body):02X})')
    f = body.split(',')
    if not f[0].endswith(kind):
        raise ValueError(f'not a {kind} sentence: {f[0]}')
    return f


def _dm_to_deg(dm, hemi):
    """NMEA ddmm.mmmm / dddmm.mmmm -> signed decimal degrees."""
    v = float(dm)
    deg = int(v // 100)
    minutes = v - deg * 100
    out = deg + minutes / 60.0
    if hemi in ('S', 'W'):
        out = -out
    return out


def parse_gprmc(line):
    """Parse a $GPRMC sentence. Returns a dict; raises ValueError on bad
    framing/checksum/status."""
    f = _nmea_split(line, 'RMC')
    if f[2] != 'A':
        raise ValueError(f'RMC status not Active: {f[2]}')
    hh, mm = int(f[1][0:2]), int(f[1][2:4])
    ss = float(f[1][4:])
    dd, mo, yy = int(f[9][0:2]), int(f[9][2:4]), 2000 + int(f[9][4:6])
    utc = datetime.datetime(yy, mo, dd, hh, mm, int(ss), tzinfo=datetime.timezone.utc)
    utc += datetime.timedelta(seconds=ss - int(ss))
    return {
        'utc': utc,
        'lat_deg': _dm_to_deg(f[3], f[4]),
        'lon_deg': _dm_to_deg(f[5], f[6]),
        'speed_mps': float(f[7]) * KNOTS_TO_MPS if f[7] else 0.0,
        # course over ground from successive positions. NOT vehicle heading;
        # unusable at low speed. Exposed for diagnostics only.
        'track_deg': float(f[8]) if f[8] else None,
        'mode': f[12] if len(f) > 12 and f[12] else None,   # A/D/F/R/E ...
    }


def parse_gpgst(line):
    """Parse a $--GST position-error-statistics sentence (per-epoch stddev).
    Standard layout: time, rms, err_smjr, err_smnr, err_orient, std_lat,
    std_lon, std_alt. NOTE: implemented from the NMEA standard; validate
    against a real device sample once GST output is enabled."""
    f = _nmea_split(line, 'GST')
    fl = lambda s: float(s) if s else None
    return {
        'time_of_day': f[1],
        'rms_m': fl(f[2]),
        'err_smjr_m': fl(f[3]),
        'err_smnr_m': fl(f[4]),
        'err_orient_deg': fl(f[5]),
        'std_lat_m': fl(f[6]),
        'std_lon_m': fl(f[7]),
        'std_alt_m': fl(f[8]),
    }


# --------------------------------------------------------------------------
# NovAtel-style ASCII (#HEADINGA)
# --------------------------------------------------------------------------

def novatel_crc32(data):
    """NovAtel 32-bit CRC (poly 0xEDB88320, init 0, no final xor), computed
    over the message between '#' and '*' (both excluded)."""
    if isinstance(data, str):
        data = data.encode('ascii')
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc & 0xFFFFFFFF


def parse_headinga(line, check_crc=True):
    """Parse a #HEADINGA long-ASCII log. Returns a dict; raises ValueError on
    bad framing/CRC."""
    line = line.strip()
    if not line.startswith('#') or '*' not in line:
        raise ValueError(f'not a NovAtel ASCII log: {line[:20]}...')
    body, crc_hex = line[1:].split('*', 1)
    if check_crc and novatel_crc32(body) != int(crc_hex[:8], 16):
        raise ValueError(f'NovAtel CRC mismatch '
                         f'(got {crc_hex[:8]}, want {novatel_crc32(body):08x})')
    header, data = body.split(';', 1)
    h = header.split(',')
    if not h[0].startswith('HEADING'):
        raise ValueError(f'not a HEADING log: {h[0]}')
    d = data.split(',')
    out = {
        'week': int(h[5]),
        'sow': float(h[6]),
        'sol_status': d[0],
        'pos_type': d[1],           # NARROW_INT = ambiguity-fixed heading
        'baseline_m': float(d[2]),
        'heading_deg': float(d[3]),  # CW from true north, main->aux antenna
        'pitch_deg': float(d[4]),
        'heading_std_deg': float(d[6]),
        'pitch_std_deg': float(d[7]),
    }
    out['utc'] = gps_to_utc(out['week'], out['sow'])
    out['heading_valid'] = (out['sol_status'] == 'SOL_COMPUTED'
                            and out['pos_type'] == 'NARROW_INT')
    return out


# --------------------------------------------------------------------------
# WGS-84 <-> local ENU
# --------------------------------------------------------------------------

def lla_to_ecef(lat_deg, lon_deg, alt_m):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    n = _A / math.sqrt(1.0 - _E2 * sl * sl)
    return ((n + alt_m) * cl * math.cos(lon),
            (n + alt_m) * cl * math.sin(lon),
            (n * (1.0 - _E2) + alt_m) * sl)


def ecef_to_lla(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - _E2))
    alt = 0.0
    for _ in range(6):
        sl = math.sin(lat)
        n = _A / math.sqrt(1.0 - _E2 * sl * sl)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1.0 - _E2 * n / (n + alt)))
    return math.degrees(lat), math.degrees(lon), alt


def _enu_basis(datum):
    lat = math.radians(datum[0])
    lon = math.radians(datum[1])
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    e = (-so, co, 0.0)
    n = (-sl * co, -sl * so, cl)
    u = (cl * co, cl * so, sl)
    return e, n, u


def lla_to_enu(lat_deg, lon_deg, alt_m, datum):
    """datum = (lat_deg, lon_deg, alt_m). Returns (east, north, up) metres."""
    px, py, pz = lla_to_ecef(lat_deg, lon_deg, alt_m)
    dx0, dy0, dz0 = lla_to_ecef(*datum)
    d = (px - dx0, py - dy0, pz - dz0)
    e, n, u = _enu_basis(datum)
    dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return dot(d, e), dot(d, n), dot(d, u)


def enu_to_lla(east, north, up, datum):
    dx0, dy0, dz0 = lla_to_ecef(*datum)
    e, n, u = _enu_basis(datum)
    x = dx0 + e[0] * east + n[0] * north + u[0] * up
    y = dy0 + e[1] * east + n[1] * north + u[1] * up
    z = dz0 + e[2] * east + n[2] * north + u[2] * up
    return ecef_to_lla(x, y, z)
