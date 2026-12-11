"""Explicit antenna / IMU / LiDAR references; all lever vectors are IMU-local.

The measured baseline heading is normalized once by NavigationMap.push.
R_world_imu is the resulting full fused attitude, not a world-frame offset.
"""
from types import SimpleNamespace
from vehicle_geometry import world_geometry
import numpy as np
from scipy.spatial.transform import Rotation
from pkg_harvester_localization.harvest_map import mount_rotation
from pkg_harvester_localization.navigation_stream import NavigationMap
from pkg_harvester_localization.inertial_filter import initialized as original_initialized
from pkg_harvester_localization.harvest_geometry import PoseSupportError

SCHEMA = 'autohar.rigid_reference.v1'
LABELS = {'imu': 'IMU 原点', 'lidar': '雷达原点', 'antenna': '左天线（融合推算）'}


def reference_from_antenna(antenna_enu, world_from_imu, imu_to_antenna, imu_to_reference):
    """p_WR = p_WA + R_WI (l_IR - l_IA); never negate by travel direction."""
    return np.asarray(antenna_enu) + np.asarray(world_from_imu) @ (
        np.asarray(imu_to_reference) - np.asarray(imu_to_antenna))


def reference_from_imu(imu_enu, world_from_imu, imu_to_reference):
    return np.asarray(imu_enu) + np.asarray(world_from_imu) @ np.asarray(imu_to_reference)


def reference_velocity(imu_velocity, world_from_imu, angular_velocity_imu, imu_to_reference):
    return np.asarray(imu_velocity) + np.asarray(world_from_imu) @ np.cross(
        angular_velocity_imu, imu_to_reference)


def initialized(z, nav, protocol):
    # Keep the original initial attitude, time selection and heading convention.
    _, _, r, index = original_initialized(z, nav, protocol)
    lever = np.asarray(protocol['lever_arm_imu_to_left_antenna_m'])
    p = reference_from_antenna(nav[0]['position_enu_m'], r, lever, np.zeros(3))
    v = reference_velocity(nav[0]['velocity_enu_mps'], r, z['gyro'][index], -lever)
    return p, v, r, index


def contract(frame_id):
    return dict(reference_schema=SCHEMA, position_reference='imu_origin',
                rotation_from='imu', rotation_to='enu', frame_id=frame_id)


def validate_contract(data, frame_id):
    for key, value in contract(frame_id).items():
        if data.get(key) != value:
            raise ValueError(f'Pose reference mismatch: {key}={data.get(key)!r}, expected {value!r}')


def reference_state(stamp_ns, chain, imu_enu, quaternion, cfg):
    r = Rotation.from_quat(quaternion).as_matrix()
    p = np.asarray(imu_enu, dtype=float)
    ant = reference_from_imu(p, r, cfg['imu_to_left_antenna_m'])
    lidar = reference_from_imu(p, r, cfg['lidar_in_imu_m'])
    # Same forward convention as the running navigation core.
    forward = r @ (mount_rotation(cfg).T @ np.array([1., 0., 0.]))
    points = dict(imu=p, lidar=lidar, antenna=ant)
    geometry = None
    labels = dict(LABELS)
    if cfg.get('vehicle_geometry'):
        geometry = world_geometry(p, r, cfg['vehicle_geometry'])
        points['vehicle'] = np.asarray(geometry['center_enu_m'])
        points['cutter'] = reference_from_imu(p, r, cfg['imu_to_cutter_m'])
        labels.update(vehicle='车辆接地中心 C', cutter='刀刃中心')
    return dict(stamp_ns=int(stamp_ns), stamp_ns_text=str(stamp_ns), chain=int(chain), frame_id=cfg['frame_id'],
                yaw_rad=float(np.arctan2(forward[1], forward[0])),
                points={k: v.tolist() for k, v in points.items()},
                offset_from_antenna_enu={k: (v-ant).tolist() for k, v in points.items()},
                antenna_kind='estimated from the fused IMU pose; not an independent GNSS measurement',
                labels=labels, vehicle_geometry=geometry, reference_schema=SCHEMA)


def sample_reference(rows, stamp_ns, cfg):
    """Use the exact existing pose interpolation and gap rejection rules."""
    if not rows:
        raise PoseSupportError('No pose support')
    origin, lidar_rotation = NavigationMap.fused_lidar_poses(
        SimpleNamespace(poses=rows, cfg=cfg), np.array([stamp_ns], dtype=np.int64))
    imu_rotation = lidar_rotation[0] * Rotation.from_matrix(
        np.asarray(cfg['lidar_to_imu_rotation']).reshape(3, 3)).inv()
    imu = origin[0] - imu_rotation.apply(cfg['lidar_in_imu_m'])
    left = max(i for i, row in enumerate(rows) if row[0] <= stamp_ns)
    return reference_state(stamp_ns, rows[left][1], imu, imu_rotation.as_quat(), cfg)


class ReferenceBuffer:
    """Keep map-frame and latest poses separate; never interpolate across a gap."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.rows = []

    def add(self, rows):
        for t, chain, p, q in rows:
            if self.rows and t <= self.rows[-1][0]:
                continue
            self.rows.append((int(t), int(chain), np.asarray(p), np.asarray(q)))
        if self.rows:
            cutoff = self.rows[-1][0] - 10_000_000_000
            self.rows = [row for row in self.rows if row[0] >= cutoff]

    def latest(self):
        return reference_state(*self.rows[-1], self.cfg) if self.rows else None

    def at(self, stamp_ns):
        if stamp_ns is None:
            return None, '尚无地图帧'
        try:
            return sample_reference(self.rows, stamp_ns, self.cfg), None
        except PoseSupportError as exc:
            return None, str(exc)
