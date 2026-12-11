"""Pure protocol helpers for the MS-6T11 NAV frame and NMEA RMC."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import struct


SYNC = b"\xaa\x44\xbd"
INFO_LENGTH = 0x6C
MESSAGE_ID = 0x0075
HEADER_SIZE = 12
FRAME_SIZE = 124
FRAME_MARKER = SYNC + bytes((INFO_LENGTH,)) + struct.pack("<H", MESSAGE_ID)
GPS_WEEK_TIME_SCALE = 0.001
ANTENNA_SETUP = "dual_antenna"

POSITION_TYPES = {
    0: "invalid",
    1: "single",
    2: "differential",
    4: "narrow_int",
    5: "float",
    7: "other_fixed",
}


class NavStreamParser:
    """Incrementally frame 0x0075 packets without interpreting a CRC."""

    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0

    def feed(self, data: bytes):
        if data:
            self.buffer.extend(data)
        frames = []
        while True:
            start = self.buffer.find(FRAME_MARKER)
            if start < 0:
                keep = min(len(self.buffer), len(FRAME_MARKER) - 1)
                discard = len(self.buffer) - keep
                if discard:
                    self.discarded_bytes += discard
                    del self.buffer[:discard]
                break
            if start:
                self.discarded_bytes += start
                del self.buffer[:start]
            if len(self.buffer) < FRAME_SIZE:
                break
            nested = self.buffer.find(FRAME_MARKER, 1, FRAME_SIZE)
            if nested >= 0:
                self.discarded_bytes += nested
                del self.buffer[:nested]
                continue
            frames.append(bytes(self.buffer[:FRAME_SIZE]))
            del self.buffer[:FRAME_SIZE]
        return frames


def _utc_ns(year, month, day, hour, minute, second):
    whole = int(math.floor(second))
    fractional_ns = int(round((second - whole) * 1_000_000_000))
    if fractional_ns == 1_000_000_000:
        whole += 1
        fractional_ns = 0
    instant = datetime(
        year, month, day, hour, minute, whole, tzinfo=timezone.utc)
    return int(instant.timestamp()) * 1_000_000_000 + fractional_ns


def decode_nav(frame: bytes):
    if len(frame) != FRAME_SIZE:
        raise ValueError("expected %d bytes, got %d" % (FRAME_SIZE, len(frame)))
    if frame[:len(FRAME_MARKER)] != FRAME_MARKER:
        raise ValueError("invalid 0x0075 frame header")

    u8 = lambda offset: frame[offset]
    u16 = lambda offset: struct.unpack_from("<H", frame, offset)[0]
    u32 = lambda offset: struct.unpack_from("<I", frame, offset)[0]
    f32 = lambda offset: struct.unpack_from("<f", frame, offset)[0]
    f64 = lambda offset: struct.unpack_from("<d", frame, offset)[0]
    h = HEADER_SIZE
    time_flags = u8(h)
    utc_second = f32(h + 7)
    gps_week_time_raw = u32(8)
    # This receiver emits an integer UTC-second value at 5 Hz. Preserve the
    # UTC calendar fields, but recover the subsecond part from the documented
    # millisecond-resolution GPS week-time field.
    second = math.floor(utc_second) + (gps_week_time_raw % 1000) * 0.001
    source_time_valid = (time_flags & 0x03) == 0x03
    source_time_ns = 0
    if source_time_valid:
        try:
            source_time_ns = _utc_ns(
                u16(h + 1), u8(h + 3), u8(h + 4), u8(h + 5),
                u8(h + 6), second)
        except (OverflowError, ValueError):
            source_time_valid = False
    position_type = u8(h + 11)
    return {
        "source_time_valid": source_time_valid,
        "source_time_ns": source_time_ns,
        "message_id": u16(4),
        "gps_week": u16(6),
        "gps_week_time_raw": gps_week_time_raw,
        "gps_sow_s": gps_week_time_raw * GPS_WEEK_TIME_SCALE,
        "time_flags": time_flags,
        "position_type": position_type,
        "position_name": POSITION_TYPES.get(position_type, "unknown"),
        "satellites_used": u8(h + 12),
        "satellites_tracked": u8(h + 13),
        "satellites_observed": u8(h + 14),
        "position_frequency_hz": u8(h + 15),
        "pdop": f32(h + 16),
        "hdop": f32(h + 20),
        "longitude_deg": f64(h + 24),
        "latitude_deg": f64(h + 32),
        "ellipsoid_height_m": f32(h + 40),
        "velocity_east_mps": f32(h + 44),
        "velocity_north_mps": f32(h + 48),
        "velocity_up_mps": f32(h + 52),
        "ecef_x_std_m": f32(h + 56),
        "ecef_y_std_m": f32(h + 60),
        "ecef_z_std_m": f32(h + 64),
        "velocity_east_std_mps": f32(h + 68),
        "velocity_north_std_mps": f32(h + 72),
        "velocity_up_std_mps": f32(h + 76),
        "height_anomaly_m": f32(h + 80),
        "ground_speed_mps": f32(h + 84),
        "heading_deg": f32(h + 88),
        "heading_flag_raw": u8(h + 92),
        "antenna_setup": ANTENNA_SETUP,
    }


def _nmea_coordinate(value, hemisphere, degree_digits):
    if not value:
        return math.nan
    degrees = int(value[:degree_digits])
    minutes = float(value[degree_digits:])
    result = degrees + minutes / 60.0
    if hemisphere in ("S", "W"):
        result = -result
    return result


def decode_rmc(sentence: str):
    raw = sentence.strip()
    fields = raw.split("*")[0].split(",")
    if len(fields) < 10 or fields[0] not in ("$GNRMC", "$GPRMC"):
        raise ValueError("not a supported RMC sentence")
    time_text = fields[1]
    date_text = fields[9]
    source_time_valid = bool(time_text and date_text)
    source_time_ns = 0
    if source_time_valid:
        try:
            base = datetime.strptime(
                date_text + time_text[:6], "%d%m%y%H%M%S").replace(
                    tzinfo=timezone.utc)
            fraction = (float("0." + time_text.split(".", 1)[1])
                        if "." in time_text else 0.0)
            source_time_ns = int(base.timestamp()) * 1_000_000_000 + int(
                round(fraction * 1_000_000_000))
        except (OverflowError, ValueError):
            source_time_valid = False
    return {
        "source_time_valid": source_time_valid,
        "source_time_ns": source_time_ns,
        "solution_status": fields[2],
        "latitude_deg": _nmea_coordinate(fields[3], fields[4], 2),
        "longitude_deg": _nmea_coordinate(fields[5], fields[6], 3),
        "speed_mps": float(fields[7]) * 0.514444 if fields[7] else math.nan,
        "track_deg": float(fields[8]) if fields[8] else math.nan,
        "mode": fields[12] if len(fields) > 12 else "",
    }
