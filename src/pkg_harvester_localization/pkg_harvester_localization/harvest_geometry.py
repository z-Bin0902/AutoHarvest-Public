"""Shared causal GNSS/IMU geometry for online and recorded harvest mapping."""
import numpy as np
from scipy.spatial.transform import Rotation
from .harvest_map import self_mask, mount_rotation


class PoseSupportError(ValueError):
    pass


def enu_positions(nav, origin):
    def ecef(lla):
        lla = np.asarray(lla, dtype=float)
        lat, lon = np.deg2rad(lla[:, 0]), np.deg2rad(lla[:, 1])
        h = lla[:, 2]; e2 = 6.6943799901413165e-3
        radius = 6378137./np.sqrt(1-e2*np.sin(lat)**2)
        return np.column_stack(((radius+h)*np.cos(lat)*np.cos(lon),
                                (radius+h)*np.cos(lat)*np.sin(lon), (radius*(1-e2)+h)*np.sin(lat)))
    la, lo = np.deg2rad(origin[:2])
    E = np.array([[-np.sin(lo), np.cos(lo), 0], [-np.sin(la)*np.cos(lo), -np.sin(la)*np.sin(lo), np.cos(la)],
                  [np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)]])
    lla = [[x['latitude_deg'], x['longitude_deg'], x['ellipsoid_height_m']] for x in nav]
    return (ecef(lla)-ecef([origin])[0])@E.T


class PoseTimeline:
    def __init__(self, imu_stamps, imu_quat, nav, config):
        self.config = config
        self.it = np.asarray(imu_stamps, dtype=np.int64) + round(config['imu_clock_shift_s']*1e9)
        self.iq = np.asarray(imu_quat, dtype=float)
        nav = [x for x in nav if x['source_time_valid'] and x['position_type'] == 4
               and x['heading_flag_raw'] == 4 and x['satellites_used'] > 0]
        self.nt = np.array([x['stamp_ns'] for x in nav], dtype=np.int64)
        if len(self.it) < 2 or len(self.nt) < 2:
            raise PoseSupportError('Need at least two valid IMU and GNSS samples')
        if np.any(np.diff(self.it) <= 0) or np.any(np.diff(self.nt) <= 0):
            raise PoseSupportError('Pose samples must have strictly increasing timestamps')
        if not np.isfinite(self.iq).all() or np.any(np.linalg.norm(self.iq, axis=1) < .5):
            raise PoseSupportError('Invalid IMU orientation')
        self.heading = np.unwrap(np.pi-np.deg2rad([x['heading_deg'] for x in nav]))
        self.gps = enu_positions(nav, config['geodetic_origin'])
        self.RIL = Rotation.from_matrix(np.array(config['lidar_to_imu_rotation']).reshape(3, 3))
        self.pIL = np.asarray(config['lidar_in_imu_m'])
        self.pIA = np.asarray(config['imu_to_left_antenna_m'])
        RBI = Rotation.from_matrix(mount_rotation(config))*self.RIL.inv()
        self.forwardI = RBI.inv().apply([1., 0., 0.])

    def poses(self, times):
        if times.min() < max(self.it[0], self.nt[0]) or times.max() > min(self.it[-1], self.nt[-1]):
            raise PoseSupportError('Waiting for bracketing pose samples or outside pose support')
        it, nt = self.it, self.nt
        ki = np.clip(np.searchsorted(it, times, side='right')-1, 0, len(it)-2)
        kn = np.clip(np.searchsorted(nt, times, side='right')-1, 0, len(nt)-2)
        if np.max(it[ki+1]-it[ki]) > round(self.config['imu_gap_limit_s']*1e9):
            raise PoseSupportError('IMU gap exceeds configured limit')
        if np.max(nt[kn+1]-nt[kn]) > round(self.config['gnss_gap_limit_s']*1e9):
            raise PoseSupportError('GNSS gap exceeds configured limit')
        ai = (times-it[ki])/(it[ki+1]-it[ki]); an = (times-nt[kn])/(nt[kn+1]-nt[kn])
        q1, q2 = self.iq[ki], self.iq[ki+1]
        q2 = q2*np.where(np.sum(q1*q2, axis=1) >= 0, 1., -1.)[:, None]
        q = (1-ai[:, None])*q1+ai[:, None]*q2
        q /= np.linalg.norm(q, axis=1)[:, None]
        rot = Rotation.from_quat(q); front = rot.apply(self.forwardI)
        yaw = (1-an)*self.heading[kn]+an*self.heading[kn+1]-np.arctan2(front[:, 1], front[:, 0])
        rot = Rotation.from_euler('z', yaw)*rot
        antenna = (1-an[:, None])*self.gps[kn]+an[:, None]*self.gps[kn+1]
        return antenna, rot

    def transform(self, points, times):
        antenna, rot = self.poses(times)
        origins = antenna+rot.apply(self.pIL-self.pIA)
        world = origins+rot.apply(self.RIL.apply(points[:, :3]))
        return np.column_stack((world, points[:, 3])).astype(np.float32), origins


def read_points(message):
    types = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
    endian = '>' if message.is_bigendian else '<'
    dtype = np.dtype({'names': [f.name for f in message.fields],
                      'formats': [(endian+types[f.datatype], (f.count,)) if f.count > 1 else endian+types[f.datatype] for f in message.fields],
                      'offsets': [f.offset for f in message.fields], 'itemsize': message.point_step})
    fields = np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                        strides=(message.row_step, message.point_step)).reshape(-1)
    return np.column_stack([fields[k] for k in ['x', 'y', 'z', 'intensity']]), fields['timestamp']


def select_points(message, config):
    if message.header.frame_id != config['input_lidar_frame']:
        raise ValueError('LiDAR frame does not match self-mask/geometry configuration: '+message.header.frame_id)
    points, timestamps = read_points(message)
    ranges = np.linalg.norm(points[:, :3], axis=1)
    valid = np.isfinite(points).all(1) & np.isfinite(timestamps) & (ranges >= config['range_m'][0]) & (ranges <= config['range_m'][1])
    removed = self_mask(points[:, :3], config) & valid
    ids = np.flatnonzero(valid & ~removed)
    if len(ids) > config['max_points_per_scan']:
        ids = ids[np.linspace(0, len(ids)-1, config['max_points_per_scan'], dtype=int)]
    times = np.rint(timestamps[ids]*1e9).astype(np.int64)
    stamp = message.header.stamp.sec*10**9+message.header.stamp.nanosec
    if len(times) and (times.min() < stamp-1000000 or times.max() > stamp+150000000):
        raise ValueError('Point timestamp outside the verified scan support')
    return points[ids], times, int(removed.sum())
