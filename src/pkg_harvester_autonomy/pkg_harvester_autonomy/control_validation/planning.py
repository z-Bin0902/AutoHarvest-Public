"""Strict opt-in wrapper around the EXISTING coverage planner, not a replacement.

The original algorithm and demos remain untouched. A rejected plan returns a
reason; field/headland dimensions are never silently repaired or shrunk.
"""
import math
from pkg_harvester_autonomy.coverage_planner import generate_segments, path_length
from .vehicle import Vehicle, transform_rectangle
from .execution import angle_error


def local_xy(field, xy):
    x, y = xy[0]-field.origin[0], xy[1]-field.origin[1]
    c, s = math.cos(field.angle), math.sin(field.angle)
    return x*c+y*s, -x*s+y*c


def validate_specs(field, cov, vehicle=None):
    vehicle = vehicle or Vehicle()
    values = (*field.origin, field.length, field.width, field.angle, cov.swath_width,
              cov.overlap, cov.headland, cov.turning_radius, cov.point_spacing, cov.turn_spacing)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("NONFINITE_SPEC")
    if min(field.length, field.width, cov.swath_width, cov.point_spacing, cov.turn_spacing) <= 0:
        raise ValueError("NONPOSITIVE_SIZE_OR_SPACING")
    if not 0 <= cov.overlap < 1:
        raise ValueError("INVALID_OVERLAP")
    if cov.headland <= 0 or 2*cov.headland >= field.length:
        raise ValueError("NO_WORK_LENGTH: require 0 < 2*headland < field.length")
    if field.width < cov.swath_width:
        raise ValueError("FIELD_NARROWER_THAN_CUTTER")
    if cov.turn_style != "omega":
        raise ValueError("UNVALIDATED_TURN_STYLE: guarded route currently supports omega only")
    if cov.turning_radius < vehicle.min_radius:
        raise ValueError("STEERING_LIMIT: radius smaller than inner-joint limit")


def envelope_metrics(segments, boundary, vehicle=None, reference="front_axle"):
    vehicle = vehicle or Vehicle()
    margins = {"body": math.inf, "header": math.inf}
    bounds = {"body": math.inf, "header": math.inf}
    outside = {"body": 0, "header": 0}
    total = 0
    for seg in segments:
        poses = seg["poses"]
        for name, box in [("body", vehicle.body_rectangle()),
                          ("header", vehicle.header_rectangle(vehicle.header_down if seg["kind"] == "swath" else vehicle.header_up))]:
            samples = []
            for p in poses:
                base = vehicle.base_pose(p) if reference == "front_axle" else p
                corners = [local_xy(boundary, q) for q in transform_rectangle(base, box)]
                margin = min(min(x, boundary.length-x, y, boundary.width-y) for x,y in corners)
                margins[name] = min(margins[name], margin)
                outside[name] += int(margin < 0)
                samples.append(margin)
            # Certificate for linear xy + shortest-yaw interpolation of these
            # poses. It is NOT a proof for Gazebo motion or unsampled CAD mesh.
            offset = vehicle.front_x if reference == "front_axle" else 0.0
            radius = max(math.hypot(x-offset, y) for x in box[:2] for y in box[2:])
            for a,b,ma,mb in zip(poses, poses[1:], samples, samples[1:]):
                movement = math.hypot(b[0]-a[0], b[1]-a[1])/2
                rotation = 2*radius*math.sin(abs(angle_error(b[2],a[2]))/4)
                bounds[name] = min(bounds[name], min(ma, mb)-movement-rotation)
        total += len(poses)
    return {"reference": reference, "sampled_margin_m": margins,
            "interpolation_margin_lower_bound_m": bounds, "outside_pose_count": outside,
            "pose_count": total, "boundary_model": "dimension-table conservative rectangles"}


def checked_segments(field, cov, boundary=None, vehicle=None, clearance=0.1):
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError('POSITIVE_CLEARANCE_REQUIRED: field boundary contact is forbidden')
    validate_specs(field, cov, vehicle)
    segments = generate_segments(field, cov)
    metric = envelope_metrics(segments, boundary or field, vehicle)
    if min(metric["interpolation_margin_lower_bound_m"].values()) < clearance:
        raise ValueError("ENVELOPE_OUTSIDE: "+str(metric["interpolation_margin_lower_bound_m"]))
    return segments


def rectangle_areas(rectangles, bounds):
    """Exact area with >=1 and >=2 swath passes; repeats do not count per sample."""
    x0,x1,y0,y1 = bounds
    rs = [(max(a,x0),min(b,x1),max(c,y0),min(d,y1)) for a,b,c,d in rectangles]
    rs = [r for r in rs if r[0]<r[1] and r[2]<r[3]]
    xs = sorted(set([x0,x1]+[v for r in rs for v in r[:2]]))
    covered = repeated = 0.0
    for left,right in zip(xs,xs[1:]):
        active = [r for r in rs if r[0] <= (left+right)/2 < r[1]]
        ys = sorted(set([y0,y1]+[v for r in active for v in r[2:]]))
        for low,high in zip(ys,ys[1:]):
            count = sum(r[2] <= (low+high)/2 < r[3] for r in active)
            area = (right-left)*(high-low)
            covered += area*(count >= 1)
            repeated += area*(count >= 2)
    return {"denominator_m2": (x1-x0)*(y1-y0), "covered_m2": covered,
            "missed_m2": (x1-x0)*(y1-y0)-covered, "repeated_m2": repeated,
            "coverage_fraction": covered/((x1-x0)*(y1-y0))}


def planning_metrics(segments, field, work_bounds, vehicle=None, reference="front_axle"):
    vehicle = vehicle or Vehicle()
    rectangles = []
    radius = math.inf
    for seg in segments:
        poses = seg["poses"]
        if seg["kind"] == "swath":
            ends = []
            for p in (poses[0],poses[-1]):
                b = vehicle.base_pose(p) if reference == "front_axle" else p
                x = b[0]+vehicle.cutting_x*math.cos(b[2])-vehicle.cutting_y*math.sin(b[2])
                y = b[1]+vehicle.cutting_x*math.sin(b[2])+vehicle.cutting_y*math.cos(b[2])
                ends.append(local_xy(field,(x,y)))
            rectangles.append((min(p[0] for p in ends),max(p[0] for p in ends),
                               ends[0][1]-vehicle.cutting_width/2,ends[0][1]+vehicle.cutting_width/2))
        for a,b,c in zip(poses,poses[1:],poses[2:]):
            ab,bc,ac = [math.hypot(q[0]-p[0],q[1]-p[1]) for p,q in [(a,b),(b,c),(a,c)]]
            cross = abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
            if cross > 1e-10:
                radius = min(radius,ab*bc*ac/(2*cross))
    return {"path_length_m": sum(path_length(s["poses"]) for s in segments),
            "reverse_distance_m": 0.0, "direction_changes": 0,
            "min_sampled_radius_m": radius if math.isfinite(radius) else None,
            "swaths": sum(s["kind"] == "swath" for s in segments),
            "whole_field": rectangle_areas(rectangles,(0,field.length,0,field.width)),
            "common_work_area": rectangle_areas(rectangles,work_bounds),
            "harvest_rectangles_field_coordinates": rectangles,
            "cutting_line_is_assumed": True,
            "crop_trampling_validated": False,
            "envelope": envelope_metrics(segments,field,vehicle,reference),
            "tracking_rmse_m": None, "tracking_p95_m": None, "tracking_max_m": None,
            "completion_time_s": None, "dynamics_validated": False}
