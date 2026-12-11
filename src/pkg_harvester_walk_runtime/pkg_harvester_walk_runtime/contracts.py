"""Existing native semantic delta contract and validated reference conversions."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

DELTA = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('semantic','<u2'),('confidence','<f4'),
                  ('flags','<u2'),('active','u1'),('layer','u1'),('kx','<i4'),('ky','<i4'),
                  ('kz','<i4'),('rgb','<u4'),('observed_s','<f4')])


def stamp_ns(stamp):
    return int(stamp.sec)*10**9+int(stamp.nanosec)


def valid_stamp(stamp, now, previous, age):
    return 0 < stamp and previous < stamp <= now+50_000_000 and now-stamp <= age*1e9


def decode_delta(msg):
    if msg.is_bigendian or msg.point_step != DELTA.itemsize or msg.height != 1:
        raise ValueError('semantic delta layout mismatch')
    expected = [(n, DELTA.fields[n][1], {('f',4):7,('u',2):4,('u',1):2,('i',4):5,('u',4):6}
                 [(DELTA[n].kind,DELTA[n].itemsize)],1) for n in DELTA.names]
    if [(f.name,f.offset,f.datatype,f.count) for f in msg.fields] != expected:
        raise ValueError('semantic delta fields mismatch')
    if msg.width > 1000000 or len(msg.data) != msg.width*DELTA.itemsize or msg.row_step != len(msg.data):
        raise ValueError('semantic delta size mismatch')
    rows = np.frombuffer(msg.data, dtype=DELTA).copy()
    if any(not np.isfinite(rows[n]).all() for n in ['x','y','z','confidence','observed_s']):
        raise ValueError('nonfinite semantic delta')
    if not np.isin(rows['semantic'],[0,1,2,3,65535]).all():
        raise ValueError('unknown semantic encoding')
    return rows


def encode_walk_semantic(values):
    """Convert planner-only walked/unknown states to the existing four-class wire schema."""
    from autohar_planning_core.planning_core import SWEPT, TRAVERSED
    values = np.asarray(values)
    result = np.full(values.shape, 65535, dtype=np.uint16)
    known = np.isin(values, [0, 1, 2, 3])
    result[known] = values[known]
    # Executed passage is the project's harvested-area policy.
    result[np.isin(values, [SWEPT, TRAVERSED])] = 2
    return result


def delta_message(rows, stamp, frame):
    from array import array
    from sensor_msgs.msg import PointCloud2, PointField
    msg = PointCloud2()
    msg.header.stamp, msg.header.frame_id = stamp, frame
    msg.height, msg.width, msg.point_step = 1, len(rows), DELTA.itemsize
    msg.row_step, msg.is_dense = len(rows)*DELTA.itemsize, True
    for n in DELTA.names:
        d = DELTA[n]
        typ = {('f',4):7,('u',2):4,('u',1):2,('i',4):5,('u',4):6}[(d.kind,d.itemsize)]
        msg.fields.append(PointField(name=n, offset=DELTA.fields[n][1], datatype=typ, count=1))
    msg.data = array('B', np.asarray(rows,dtype=DELTA).tobytes())
    return msg


def navigation_pose(data, vehicle):
    if (data.get('reference_schema') != 'autohar.rigid_reference.v1' or
            data.get('position_reference') != 'imu_origin' or
            data.get('rotation_from') != 'imu' or data.get('rotation_to') != 'enu'):
        raise ValueError('navigation frame/reference contract mismatch')
    rows = data.get('poses', [])
    if len(rows) < 2:
        raise ValueError('two timestamped poses required for measured velocity')
    def convert(row):
        stamp, chain, p, q = row
        p, q = np.asarray(p,float), np.asarray(q,float)
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p,q]).all():
            raise ValueError('invalid fused pose')
        if abs(np.linalg.norm(q)-1) > .01:
            raise ValueError('invalid attitude quaternion')
        rotation = Rotation.from_quat(q)
        center = p+rotation.apply(vehicle['imu_to_track_contact_midpoint_m'])
        forward = rotation.apply(np.array(vehicle['rotation_C_from_IMU']).T @ np.array([1.,0.,0.]))
        return int(stamp), int(chain), center, math.atan2(forward[1],forward[0])
    latest = convert(rows[-1])
    published = data.get('reference_points',{}).get('points',{}).get('vehicle')
    if published is not None and np.linalg.norm(np.asarray(published)-latest[2]) > .05:
        raise ValueError('provider uses different measured vehicle geometry')
    # Velocity from the same chain only: across a localization reset the two poses are not comparable.
    same = [r for r in rows[:-1] if int(r[1]) == latest[1] and r[0] <= latest[0]-10000000]
    previous = next((convert(r) for r in reversed(same) if r[0] <= latest[0]-100000000),
                    convert(same[-1]) if same else None)
    dt = (latest[0]-previous[0])/1e9 if previous else 0.
    if previous is None or not .01 <= dt <= .5:
        raise ValueError('pose discontinuity')
    displacement = latest[2]-previous[2]
    v = (displacement[0]*math.cos(latest[3])+displacement[1]*math.sin(latest[3]))/dt
    w = math.atan2(math.sin(latest[3]-previous[3]), math.cos(latest[3]-previous[3]))/dt
    status = data.get('navigation_status',{})
    return dict(stamp=latest[0], chain=latest[1], frame=data['frame_id'], geodetic_origin=data.get('geodetic_origin'),
                pose=(float(latest[2][0]),float(latest[2][1]),latest[3]), z=float(latest[2][2]),
                # drive_eligible (gnss_priority): also true while the IMU bridges a short GNSS loss
                v=float(v), w=float(w), valid=bool(status.get('drive_eligible',status.get('map_eligible',False))),
                nav_reason=str(status.get('reason','')), nav_mode=str(status.get('mode','fused')),
                gnss_fix_stamp_ns=int(status.get('gnss_fix_stamp_ns') or 0),
                imu_bridge_until_ns=int(status.get('imu_bridge_until_ns') or 0))


def pose_availability(pose, now, pose_timeout):
    """Reason if unavailable, and seconds this specific pose can still be used."""
    if not pose:
        return 'waiting_for_pose', 0.
    age_ns = now - pose['stamp']
    if age_ns < 0:
        return 'pose_stamp_in_future', 0.
    remaining_ns = pose_timeout * 1e9 - age_ns
    if remaining_ns <= 0:
        return 'pose_stale', 0.
    if not pose['valid']:
        reason = pose.get('nav_reason') or 'pose_invalid'
        return ('pose_invalid' if reason.startswith('ready') else reason), 0.
    if pose.get('nav_mode') == 'imu_bridge':
        deadline = pose.get('imu_bridge_until_ns', 0)
        if not 0 < pose.get('gnss_fix_stamp_ns', 0) <= now < deadline:
            return 'imu_bridge_unavailable', 0.
        remaining_ns = min(remaining_ns, deadline - now)
    return '', remaining_ns / 1e9


def input_readiness(pose, map_stamp, now, pose_timeout, map_timeout, map_grace_until_ns=0):
    """Bound navigation and map use by source time, including one GNSS outage."""
    reason, _ = pose_availability(pose, now, pose_timeout)
    pose_ok = not reason
    map_ok = bool(0 < map_stamp <= now and (
        now - map_stamp < map_timeout * 1e9 or
        (pose_ok and now < map_grace_until_ns)))
    return pose_ok, map_ok
