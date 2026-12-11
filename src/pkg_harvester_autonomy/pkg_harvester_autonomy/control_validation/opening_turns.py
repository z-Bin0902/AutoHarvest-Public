"""CPU-only turn candidates for the front-drive, rear-steer simulation model.

An analytic F-R-F turn is a candidate, not permission to drive or harvest.
It joins opposing parallel passes; arbitrary field corners need another local
search. No cleared headland is created by this module.
"""
import math

from pkg_harvester_autonomy.reversible_coverage_demo import turn_controls
from .vehicle import integrate, transform_rectangle
from .virgin_field import front_box, lift_envelope


def swept_bounds(start, controls, vehicle):
    """Exact AABB of conservative body/header rectangles along circular arcs.

    Includes interior angular extrema and the full header lift envelope. The
    bounding rectangle is a geometric size diagnostic, NOT a cleared crop area.
    """
    boxes = [front_box(vehicle, vehicle.body_rectangle()),
             front_box(vehicle, lift_envelope(vehicle))]
    points = []
    pose = start
    for distance, curvature in controls:
        end = integrate(pose, distance, curvature)
        for box in boxes:
            poses = [pose, end]
            if abs(curvature) > 1e-12:
                lo,hi = sorted((pose[2],end[2]))
                for x in box[:2]:
                    for y in box[2:]:
                        for phase in (math.atan2(1/curvature-y,x),
                                      math.atan2(-x,1/curvature-y)):
                            for n in range(math.ceil((lo-phase)/math.pi),
                                           math.floor((hi-phase)/math.pi)+1):
                                poses.append(integrate(pose,
                                    (phase+n*math.pi-pose[2])/curvature,curvature))
            for p in poses:
                points.extend(transform_rectangle(p,box))
        pose = end
    return [min(x for x,y in points),max(x for x,y in points),
            min(y for x,y in points),max(y for x,y in points)]


def three_point_candidate(vehicle, gap=2.565, radius=6.5, side=1,
                          start=(0.,0.,0.), sample_spacing=.025):
    values = [gap,radius,sample_spacing,*start]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('NONFINITE_TURN')
    if side not in (-1,1) or not 0 < gap < 2*radius:
        raise ValueError('THREE_POINT_FAMILY_REQUIRES_0_GAP_LT_2R_AND_SIDE_PM1')
    if radius < vehicle.min_radius or not .005 <= sample_spacing <= .05 or radius > 100:
        raise ValueError('TURN_RADIUS_OR_SAMPLING_LIMIT')
    controls = turn_controls(gap,radius,side)
    pose = tuple(start)
    samples, segments = [], []
    length = 0.
    for index,(distance,curvature) in enumerate(controls):
        gear = 1 if distance > 0 else -1
        joints = vehicle.joint_angles(curvature)
        if max(abs(v) for v in joints) > vehicle.joint_limit+1e-10:
            raise ValueError('REAR_JOINT_LIMIT')
        n = math.ceil(abs(distance)/sample_spacing)
        first = len(samples)
        for i in range(n+1):
            p = integrate(pose,distance*i/n,curvature)
            stop = i in (0,n)
            samples.append(dict(x=p[0],y=p[1],yaw=p[2],gear=gear,
                                curvature=curvature,segment=index,kind='maneuver',
                                rear_joint_right_rad=joints[0],
                                rear_joint_left_rad=joints[1],
                                stop_required=stop,
                                speed_mps=0. if stop else (.3 if gear > 0 else -.15),
                                s_m=length+abs(distance)*i/n))
        segments.append(dict(gear=gear,signed_length_m=distance,curvature=curvature,
                             first=first,last=len(samples)-1,
                             requires_stopped_before_start=True,
                             header_command='up',harvesting=False,
                             steering_feedback_required=True,
                             direction_feedback_required=True))
        pose = integrate(pose,distance,curvature)
        length += abs(distance)
    x,y,a = start
    expected = (x-side*gap*math.sin(a),y+side*gap*math.cos(a),a+side*math.pi)
    position_error = math.hypot(pose[0]-expected[0],pose[1]-expected[1])
    heading_error = abs(math.remainder(pose[2]-expected[2],2*math.pi))
    if position_error > 1e-8 or heading_error > 1e-8:
        raise ValueError('TURN_ENDPOINT_MISMATCH')
    return dict(executable=False,reference='front_nonsteering_axle',
                family='analytic_forward_reverse_forward',
                gear_changes=2,start=list(start),end=list(pose),
                position_error_m=position_error,heading_error_rad=heading_error,
                radius_m=radius,gap_m=gap,path_length_m=length,
                whole_vehicle_swept_bounds_m=swept_bounds(start,controls,vehicle),
                prior_harvest_validation='REQUIRED_NOT_PERFORMED_BY_GENERATOR',
                clearance_m=0.1,segments=segments,samples=samples)
