"""User-measured dual-track geometry. No control messages or pose estimation.

All supplied positions are in C (front/left/up, track-contact midpoint).
The mapping core remains IMU-referenced. Transform to C exactly once at the
consumer boundary, with the full current attitude, including on turns.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from pkg_harvester_localization.harvest_map import mount_rotation

SCHEMA = 'autohar.measured_tracked_vehicle.v1'
FRAME = 'track_contact_midpoint_ground_flu'
FIELDS = ('imu_x imu_y imu_z antenna_x antenna_y antenna_z body_width body_left body_right '
          'body_front body_rear track_gauge left_track_width right_track_width '
          'left_contact_length right_contact_length contact_center_dx header_overhang_left '
          'header_overhang_right cutter_x cutter_y cutting_width cutter_z header_front_x '
          'header_rear_x left_radius right_radius overlap boundary_margin obstacle_margin lateral_error').split()


def rectangle(bounds, z=0.):
    xmin, xmax, ymin, ymax = bounds
    return [[xmin,ymin,z],[xmax,ymin,z],[xmax,ymax,z],[xmin,ymax,z]]


def from_measurements(data, navigation, input_sha256):
    if (data.get('schema') != 'autohar.tracked_vehicle_parameters.user_input.v2'
            or data.get('vehicle_type') != 'dual_track'
            or data.get('project') != 'ws_AutoHar_v2.0'
            or data.get('reference_frame',{}).get('id') != FRAME
            or data.get('units',{}).get('positions_and_lengths') != 'm'):
        raise ValueError('Expected measured dual-track C-frame input in metres')
    if data.get('invalid_entries'):
        raise ValueError('Input contains unresolved numeric entries')
    measurement = data['measurement']
    if measurement.get('mount_state') != 'unchanged':
        raise ValueError('Mount rotation must be confirmed before applying offsets')
    if measurement.get('scope') != 'same_as_37min' or measurement.get('header_state') != 'working':
        raise ValueError('This replay requires confirmed historical-session and working-header scope')
    v = {k:data['values'].get(k) for k in FIELDS}
    if any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) for x in v.values()):
        raise ValueError('Required measured configuration contains a blank or nonfinite value')
    signed = {'imu_x','imu_y','antenna_x','antenna_y','contact_center_dx','cutter_x','cutter_y','header_front_x','header_rear_x'}
    if any(x<0 for k,x in v.items() if k not in signed):
        raise ValueError('Unsigned distances cannot be negative')
    positive = ['body_width','body_left','body_right','body_front','body_rear','track_gauge','left_track_width','right_track_width','left_contact_length','right_contact_length','cutting_width']
    if any(v[k]<=0 for k in positive): raise ValueError('Geometry dimensions must be positive')
    if abs(v['body_width']-v['body_left']-v['body_right'])>.020001:
        raise ValueError('Body lateral extents disagree with total width')
    if v['header_front_x']<=v['header_rear_x']: raise ValueError('Reversed header X bounds')
    if v['overlap']>=v['cutting_width']: raise ValueError('Overlap must be less than working width')
    if measurement.get('pivot_turn')=='not_supported' and min(v['left_radius'],v['right_radius'])<=0:
        raise ValueError('No-pivot vehicle requires a positive turning radius')
    g,dx=v['track_gauge'],v['contact_center_dx']
    if g<=(v['left_track_width']+v['right_track_width'])/2: raise ValueError('Track contacts overlap')
    body=[-v['body_rear'],v['body_front'],-v['body_right'],v['body_left']]
    header=[v['header_rear_x'],v['header_front_x'],-v['body_right']-v['header_overhang_right'],v['body_left']+v['header_overhang_left']]
    left=[dx/2-v['left_contact_length']/2,dx/2+v['left_contact_length']/2,g/2-v['left_track_width']/2,g/2+v['left_track_width']/2]
    right=[-dx/2-v['right_contact_length']/2,-dx/2+v['right_contact_length']/2,-g/2-v['right_track_width']/2,-g/2+v['right_track_width']/2]
    for b in [left,right]:
        if b[0]<body[0]-.02 or b[1]>body[1]+.02 or b[2]<body[2]-.02 or b[3]>body[3]+.02:
            raise ValueError('Track contact exceeds measured body bounds')
    if not (header[0]<=v['cutter_x']<=header[1] and header[2]-.02<=v['cutter_y']-v['cutting_width']/2 and v['cutter_y']+v['cutting_width']/2<=header[3]+.02):
        raise ValueError('Cutting line exceeds header envelope')
    rotation=mount_rotation(navigation)
    imu=np.array([v[k] for k in ['imu_x','imu_y','imu_z']])
    antenna=np.array([v[k] for k in ['antenna_x','antenna_y','antenna_z']])
    cutter=np.array([v[k] for k in ['cutter_x','cutter_y','cutter_z']])
    lidar=imu+rotation@np.asarray(navigation['lidar_in_imu_m'])
    polygons={k:rectangle(b) for k,b in [('body',body),('left_track',left),('right_track',right),('header',header)]}
    polygons['cutting_line']=[[v['cutter_x'],v['cutter_y']-v['cutting_width']/2,v['cutter_z']],
                              [v['cutter_x'],v['cutter_y']+v['cutting_width']/2,v['cutter_z']]]
    return dict(schema=SCHEMA,frame_id=FRAME,vehicle_type='dual_track',input_sha256=input_sha256,
        source_measurement=copy.deepcopy(measurement),measured_values_m=v,
        rotation_C_from_IMU=rotation.tolist(),rotation_basis='existing mount_rotation; user confirmed unchanged installation',
        positions_C_m=dict(imu=imu.tolist(),antenna=antenna.tolist(),lidar=lidar.tolist(),vehicle=[0.,0.,0.],cutter=cutter.tolist()),
        imu_to_left_antenna_m=(rotation.T@(antenna-imu)).tolist(),
        imu_to_track_contact_midpoint_m=(rotation.T@-imu).tolist(),
        imu_to_cutter_m=(rotation.T@(cutter-imu)).tolist(),
        bounds_C_m=dict(body=body,header=header,left_track=left,right_track=right),polygons_C_m=polygons,
        body_length_m=v['body_front']+v['body_rear'],overall_length_m=max(v['body_front'],v['header_front_x'])+v['body_rear'],
        track_outer_width_m=g+(v['left_track_width']+v['right_track_width'])/2,
        header_outer_width_m=header[3]-header[2],effective_cutting_width_m=v['cutting_width'],
        planning=dict(reference_frame=FRAME,kinematics='differential_tracked',geometric_track_gauge_m=g,
            body_bounds_C_m=copy.deepcopy(body),header_bounds_C_m=copy.deepcopy(header),
            footprint_polygons_C_m={k:copy.deepcopy(polygons[k]) for k in ['body','left_track','right_track','header']},
            geometry_kind='measured footprint; no driving permission or collision costmap',
            effective_track_gauge_m=None,minimum_left_radius_m=v['left_radius'],minimum_right_radius_m=v['right_radius'],
            pivot_turn_supported=measurement['pivot_turn']=='supported',working_width_m=v['cutting_width'],
            overlap_m=v['overlap'],swath_spacing_m=v['cutting_width']-v['overlap'],
            boundary_margin_m=v['boundary_margin'],obstacle_margin_m=v['obstacle_margin'],
            lateral_error_target_m=v['lateral_error'],control_enabled=False,slip_calibrated=False,
            status='measured_geometry_for_offline_planning; no route or drive command generated'),
        instantaneous_rotation_center_assumed=False,
        unmodified_lidar_self_filter_reason='Measured XY footprint is not a measured 3D body/header volume; retain existing self-mask and record separately')


def world_geometry(imu_enu, world_from_imu, vehicle):
    """Full rigid transform for C, not an XY heading shortcut or world offset."""
    r=np.asarray(world_from_imu,dtype=float);p=np.asarray(imu_enu,dtype=float)
    c=p+r@np.asarray(vehicle['imu_to_track_contact_midpoint_m'])
    rc=r@np.asarray(vehicle['rotation_C_from_IMU']).T
    if not (np.isfinite(c).all() and np.isfinite(rc).all()): raise ValueError('Nonfinite world pose')
    return dict(reference_frame=FRAME,center_enu_m=c.tolist(),rotation_world_from_C=rc.tolist(),
        polygons_enu_m={k:(np.asarray(points)@rc.T+c).tolist() for k,points in vehicle['polygons_C_m'].items()},
        source_measurement_sha256=vehicle['input_sha256'],geometry_kind='measured ground footprint and cutting line; not collision costmap')
