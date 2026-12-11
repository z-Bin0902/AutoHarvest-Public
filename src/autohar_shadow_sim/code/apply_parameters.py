"""Turn a submitted vehicle/sensor parameter sheet into a NEW config set for this simulation.

Input: the form's JSON (schema v3, or the earlier v2 vehicle-only sheet).
Output: config/applied/<UTC>/ with run.json (navigation + projection), sim.json,
vehicle_geometry.json, the input copy and application_report.json.
Base configs, raw recordings and earlier releases are never modified. Nothing is launched.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from sim_paths import ROOT, load_config  # noqa: E402
SIM = load_config()   # sim.json + the shared algorithm configuration (what the simulation actually runs)
sys.path.insert(0, str(Path(SIM['base_root']) / 'code'))
import numpy as np  # noqa: E402
from vehicle_geometry import from_measurements, FIELDS as VEHICLE_FIELDS  # noqa: E402

R0_CAMERA_LIDAR = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])  # optical axes from LiDAR axes
SENSOR_PREFIXES = ('imu_', 'antenna', 'gnss_', 'lidar_', 'cam_')
MOTION = dict(v_harvest='v_harvest', v_turn_cut='v_turn_cut', v_reverse='v_reverse', v_transit='v_transit',
              accel='accel', decel='decel')


def rpy(roll, pitch, yaw):
    """R = Rz(yaw)·Ry(pitch)·Rx(roll), degrees; the form uses the same convention."""
    r, p, y = (math.radians(a or 0.) for a in (roll, pitch, yaw))
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def heading_constant(antenna, antenna2, submitted, current):
    """The navigation constant (heading=(raw-offset), yaw=pi-heading) depends on which antenna the receiver
    treats as the baseline origin, which antenna coordinates alone cannot tell. The recorded motion fixes it
    (evidence/heading_offset_check_20261030.json), so the verified value is kept; a different submission is
    reported, not applied. Returns (offset to apply, note, pending-or-None)."""
    def wrap(a):
        return (a + 180.) % 360. - 180.
    note = None
    if antenna2 is not None:
        beta = math.degrees(math.atan2(antenna2[1] - antenna[1], antenna2[0] - antenna[0]))
        note = '主→副天线方向 β=%.1f°（车头为 0°、向左为正），仅作几何记录，不参与航向换算' % beta
    if abs(wrap(submitted - current)) <= 1e-6:
        return current, note, None
    return current, note, ('提交的航向换算常数 %.1f° 未应用：它由接收机航向约定决定，录包中车头与 GNSS 速度方向只在 %.1f° 时一致'
                           '（evidence/heading_offset_check_20261030.json）；更换接收机或天线接法后需用新录包重新核对' % (submitted, current))


# User convention (2026-10-30): receiver heading = vehicle heading + X (compass, clockwise). Standard
# install = main antenna left, secondary right, X = 90; main/secondary swapped, X = 270. The receiver
# outputs the MAIN antenna's position. Code: heading = (raw - offset) % 360, ENU yaw = pi - heading,
# so raw = compass + 90 + offset, i.e. offset = X - 90.
INSTALL_X = {'standard': 90., 'swapped': 270.}
INSTALL_NAMES = {'standard': '正装（主天线左、从天线右）', 'swapped': '反装（主天线右、从天线左）'}
# The 37-minute recording (2026-10-08) was taken with the antennas swapped: the east ridge seen driving
# south vs north agrees only with the right antenna as position antenna (evidence/ridge_by_heading_full_*.json)
# and the receiver heading is the travel direction + 268.9 deg (evidence/heading_relation_user_convention_20261030.json).
RECORDING_37MIN = dict(installation='swapped', heading_relation_deg=270.)


def gnss_installation(g, scope):
    """Position antenna (C frame), code heading offset, notes and pending items for a v3 GNSS block that
    names the physical left/right antennas and the installation."""
    inst = g['installation']
    if inst not in INSTALL_X:
        raise ValueError('Unknown antenna installation: %r' % inst)
    left, right = [float(x) for x in g['left_antenna_C_m']], [float(x) for x in g['right_antenna_C_m']]
    if not left[1] > right[1]:
        raise ValueError('左侧天线 y 必须大于右侧天线 y（C 系 y 向左为正）')
    x = float(g['heading_relation_deg'] if g.get('heading_relation_deg') is not None else INSTALL_X[inst]) % 360.
    notes, pending = [], []
    if scope == 'same_as_37min':
        rec = RECORDING_37MIN
        if inst != rec['installation'] or abs((x - rec['heading_relation_deg'] + 180.) % 360. - 180.) > 1e-6:
            pending.append('提交为 %s、航向 = 车头 + %.0f°，但 37 分钟录包实测为%s、+%.0f°（田埂往返与航向核对），'
                           '本录包仿真仍按录包实测；新安装请把适用范围改为“仅当前实车／之后的新采集”'
                           % (INSTALL_NAMES[inst], x, INSTALL_NAMES[rec['installation']], rec['heading_relation_deg']))
            inst, x = rec['installation'], rec['heading_relation_deg']
    elif abs((x - INSTALL_X[inst] + 180.) % 360. - 180.) > 1e-6:
        pending.append('航向关系 +%.0f° 与%s应有的 +%.0f° 不一致；已按提交值换算，请核对接收机设置'
                       % (x, INSTALL_NAMES[inst], INSTALL_X[inst]))
    main = left if inst == 'standard' else right
    offset = (x - 90.) % 360.
    notes.append('天线%s：接收机输出%s天线位置 (%.3f, %.3f, %.3f)；组合导航航向 = 车头航向 + %.0f° → 代码常数 %.0f°'
                 % (INSTALL_NAMES[inst], '左侧' if inst == 'standard' else '右侧', *main, x, offset))
    return main, offset, inst, x, notes, pending


def as_v2(data):
    """Vehicle part in the exact v2 shape from_measurements() validates."""
    m = dict(data.get('measurement') or {})
    return dict(schema='autohar.tracked_vehicle_parameters.user_input.v2', vehicle_type='dual_track',
                project='ws_AutoHar_v2.0', reference_frame=dict(id='track_contact_midpoint_ground_flu'),
                units=dict(positions_and_lengths='m'), invalid_entries={},
                measurement={k: m.get(k) for k in ['vehicle', 'date', 'method', 'scope', 'header_state',
                                                   'mount_state', 'pivot_turn', 'notes']},
                values={k: data['values'].get(k) for k in VEHICLE_FIELDS})


def apply(data, base_cfg, sim_cfg, input_sha):
    schema = data.get('schema')
    if schema not in ('autohar.vehicle_sensor_parameters.user_input.v3', 'autohar.tracked_vehicle_parameters.user_input.v2'):
        raise ValueError('Unknown parameter schema: %r' % schema)
    cfg = copy.deepcopy(base_cfg)
    sim = copy.deepcopy(sim_cfg)
    nav = cfg['navigation']
    notes, pending = [], []
    s = data.get('sensors') or {}
    if s:
        imu = s['imu']
        nav['mount_pitch_deg'] = float(imu['mount_pitch_deg'])
        if abs(imu.get('mount_roll_deg') or 0) > 1e-9 or abs(imu.get('mount_yaw_deg') or 0) > 1e-9:
            pending.append('IMU 安装横滚/偏航非零：现有定位核心 mount_rotation() 只读俯仰角，未写入，需要先改定位代码')
        nav['imu_clock_shift_s'] = float(imu['clock_shift_s'])
        g = s['gnss']
        if g.get('installation'):
            main, offset, inst, x, n, w = gnss_installation(g, (data.get('measurement') or {}).get('scope'))
            notes += n
            pending += w
            data = dict(data, values=dict(data['values'], antenna_x=main[0], antenna_y=main[1], antenna_z=main[2]))
            antenna_install = dict(installation=inst, heading_relation_deg=x, position_antenna_C_m=main,
                                   left_antenna_C_m=g['left_antenna_C_m'], right_antenna_C_m=g['right_antenna_C_m'])
        else:   # earlier v3 exports: position antenna given directly, heading constant verified from the recording
            offset, note, warn = heading_constant(g['antenna_C_m'], g.get('antenna2_C_m'),
                                                  float(g['heading_offset_deg']), float(nav['gnss_heading_offset_deg']))
            if note:
                notes.append(note)
            if warn:
                pending.append(warn)
            antenna_install = None
        nav['gnss_heading_offset_deg'] = offset
        nav['lidar_in_imu_m'] = [float(x) for x in s['lidar']['in_imu_m']]
        nav['lidar_to_imu_rotation'] = [float(x) for x in rpy(*s['lidar']['rotation_rpy_deg']).ravel()]
        c = s['camera']
        p = cfg['projection']
        p.update(fx=float(c['fx']), fy=float(c['fy']), cx=float(c['cx']), cy=float(c['cy']),
                 distortion_coefficients=[float(x) for x in c['distortion_k1k2p1p2k3']],
                 expected_image_width=int(c['width']), expected_image_height=int(c['height']))
        center = np.array(c['in_lidar_m'], float)
        r_cl = R0_CAMERA_LIDAR @ rpy(*c['extra_rotation_rpy_deg']).T
        p['camera_center_in_lidar_m'] = center.tolist()
        p['r_camera_lidar'] = [float(x) for x in r_cl.ravel()]
        p['t_camera_lidar_m'] = [float(x) for x in (-r_cl @ center)]
        p['intrinsics_source'] = {'nominal_8mm': '8mm_nominal_from_3p45um_pixel_pitch', 'calibrated': 'user_calibration',
                                  'other': 'user_reported_other'}.get(c.get('intrinsics_source'), p['intrinsics_source'])
        if c.get('intrinsics_source') == 'calibrated':
            p['calibration_state'] = 'user_supplied_calibration_unverified'
        cfg['roi_bottom'] = int(c['roi_bottom'])
        nav['camera_roi_bottom'] = int(c['roi_bottom'])
        if c.get('exposure_delay_ms') is not None:
            notes.append('触发到曝光延迟 %.3f ms 已记录；当前配对仍用原有时间戳，未做曝光补偿' % c['exposure_delay_ms'])
        cfg['sensor_parameters'] = dict(source='form v3', antenna2_C_m=s['gnss'].get('antenna2_C_m'),
                                        antenna_installation=antenna_install,
                                        camera_exposure_delay_ms=c.get('exposure_delay_ms'))
    vehicle = from_measurements(as_v2(data), nav, input_sha)
    nav['imu_to_left_antenna_m'] = vehicle['imu_to_left_antenna_m']
    nav['fusion']['lever_arm_imu_to_left_antenna_m'] = vehicle['imu_to_left_antenna_m']
    nav['imu_to_track_contact_midpoint_m'] = vehicle['imu_to_track_contact_midpoint_m']
    nav['imu_to_cutter_m'] = vehicle['imu_to_cutter_m']
    nav['vehicle_geometry'] = vehicle
    cfg['vehicle'] = vehicle
    v = data['values']
    if v.get('planning_overlap') is not None:
        sim['planning']['overlap_m'] = float(v['planning_overlap'])
    for k, key in MOTION.items():
        if v.get(k) is not None:
            sim['control'][key] = float(v[k])
    from autohar_planning_core import check_speed_limits
    check_speed_limits(sim)   # a form value above the C8 limit (0.6 m/s) is rejected, not simulated
    notes.append('LiDAR 自车过滤盒保持原值（实测为平面轮廓，未给三维占据体积）')
    return cfg, sim, vehicle, notes, pending


def diff(a, b, path=''):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ('vehicle_geometry', 'vehicle', 'sensor_parameters'):
                continue
            out += diff(a.get(k), b.get(k), f'{path}.{k}' if path else k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(not isinstance(x, (dict, list)) for x in a + b):
        if any(not _close(x, y) for x, y in zip(a, b)):
            out.append((path, a, b))
    elif not _close(a, b):
        out.append((path, a, b))
    return out


def _close(x, y):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return abs(float(x) - float(y)) <= 1e-9 * max(1., abs(float(x)), abs(float(y)))
    return x == y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='form JSON (v3) or v2 vehicle sheet')
    ap.add_argument('--out', help='output directory (default config/applied/<UTC>)')
    args = ap.parse_args()
    src = Path(args.input)
    raw = src.read_bytes()
    data = json.loads(raw)
    if isinstance(data, dict) and 'fields' in data and 'values' not in data:   # ArtifactData document export
        data = data['fields']
    base_cfg = json.loads(Path(SIM['base_config']).read_text())
    cfg, sim, vehicle, notes, pending = apply(data, base_cfg, SIM, hashlib.sha256(raw).hexdigest())
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    out = Path(args.out) if args.out else ROOT / 'config/applied' / stamp
    out.mkdir(parents=True, exist_ok=False)
    sim['base_config'] = str((out / 'run.json').resolve()).replace('/Volumes/router-home/', '/home/router/')
    changes = diff(base_cfg, cfg) + [('sim.' + p, a, b) for p, a, b in diff(SIM, sim) if p != 'base_config']
    sensor_changed = any(p.startswith(('navigation.', 'projection.', 'roi_bottom')) and not p.startswith(
        ('navigation.imu_to_track_contact_midpoint_m', 'navigation.imu_to_cutter_m')) for p, _, _ in changes)
    report = dict(
        input=str(src), input_sha256=hashlib.sha256(raw).hexdigest(), schema=data.get('schema'),
        measurement=data.get('measurement'), form_validation=data.get('validation'),
        changed=[dict(path=p, old=a, new=b) for p, a, b in changes],
        rerun=('需要重跑整包链路（定位杆臂/投影/安装角改变，地图会变）：SIM_CONFIG=' + str(out / 'sim.json') + ' bash code/run_full.sh --output results/full_<UTC>')
        if sensor_changed else ('只影响规划与显示：SIM_CONFIG=' + str(out / 'sim.json') + ' 运行 run_saved.py 快速复算，再用 run_full.sh 重新出视频'),
        pending_not_applied=pending, notes=notes, base_config=SIM['base_config'],
        base_configs_modified=False, raw_data_touched=False, vehicle_control_enabled=False)
    for name, obj in [('run.json', cfg), ('sim.json', sim), ('vehicle_geometry.json', vehicle),
                      ('input.json', data), ('application_report.json', report)]:
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(json.dumps(dict(out=str(out), changed=len(changes), sensor_changed=sensor_changed, pending=pending),
                     ensure_ascii=False, indent=1))
    for p, a, b in changes:
        print('  %-55s %s -> %s' % (p, json.dumps(a)[:60], json.dumps(b)[:60]))


if __name__ == '__main__':
    main()
