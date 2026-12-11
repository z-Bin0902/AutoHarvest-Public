"""Fields2Cover CPU candidate planner for the existing AutoHarvest vehicle.

No ROS publisher or hardware output. Saved point clouds are NOT field boundaries.
The initial field is unharvested; geometric insets never clear crop. A candidate
is kept separate from the forward-only mission executor until validated.
"""
from dataclasses import asdict, dataclass
import argparse
import json
import math
from pathlib import Path

from .control_validation.vehicle import Vehicle, transform_rectangle
from .control_validation.virgin_field import lift_envelope


@dataclass(frozen=True)
class F2CConfig:
    working_width_m: float = 2.85  # configured assumption, NOT header shell width
    overlap_fraction: float = 0.10
    turning_radius_m: float = 6.5  # radius of front non-steering axle reference
    boundary_clearance_m: float = 0.10
    swath_angle_deg: float = 0.0
    sample_spacing_m: float = 0.05
    max_samples: int = 80000
    route_time_limit_s: int = 1

    def validate(self, vehicle):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('NONFINITE_CONFIG')
        if self.working_width_m <= 0 or not 0 <= self.overlap_fraction < .5:
            raise ValueError('INVALID_WORK_WIDTH_OR_OVERLAP')
        if self.turning_radius_m < vehicle.min_radius:
            raise ValueError('REAR_STEERING_LIMIT')
        if not 0 < self.boundary_clearance_m or not 0 < self.sample_spacing_m <= .05:
            raise ValueError('POSITIVE_CLEARANCE_AND_FINE_SAMPLING_REQUIRED')
        if not 100 <= self.max_samples <= 200000 or not 1 <= self.route_time_limit_s <= 10:
            raise ValueError('INVALID_RESOURCE_LIMIT')


def _deps():
    try:
        import fields2cover as f2c
        import shapely.geometry as geom
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError('FIELDS2COVER_OR_SHAPELY_UNAVAILABLE: no fallback planner') from exc
    if not str(getattr(f2c, '__version__', '')).startswith('2.1.'):
        raise RuntimeError('UNVERIFIED_FIELDS2COVER_VERSION: require tested 2.1.x API')
    return f2c, geom, unary_union


def _cell(f2c, polygon):
    cell = f2c.Cell()
    for coords in [polygon.exterior.coords] + [r.coords for r in polygon.interiors]:
        ring = f2c.LinearRing()
        for x,y in coords:
            ring.addPoint(f2c.Point(float(x),float(y)))
        cell.addRing(ring)
    return cell


def _body_box(vehicle):
    # A simulation variant must supply BOTH collision and visual envelopes.
    # Union with the selected model's mesh, not the original wider CAD model.
    x0,x1,y0,y1 = vehicle.body_rectangle()
    a,b,c,d = vehicle.mesh_body_rectangle()
    return min(x0,a), max(x1,b), min(y0,c), max(y1,d)


def _heading_delta(a,b):
    return math.atan2(math.sin(b-a), math.cos(b-a))


def _sample_states(states, spacing, max_samples):
    """Explicit linear-XY / shortest-yaw representation, preserving native cusps."""
    samples=[]
    for a,b in zip(states,states[1:]):
        dx,dy=b['x']-a['x'],b['y']-a['y'];da=_heading_delta(a['yaw'],b['yaw'])
        count=max(1,math.ceil(math.hypot(dx,dy)/spacing),math.ceil(abs(da)/.01))
        if len(samples)+count+1>max_samples:
            raise ValueError('PATH_SAMPLE_LIMIT')
        for j in range(count):
            t=j/count
            samples.append(dict(x=a['x']+t*dx,y=a['y']+t*dy,yaw=a['yaw']+t*da,
                                gear=a['gear'],kind=a['kind'],stop_required=False))
    if states:
        samples.append(dict(states[-1],stop_required=True))
    if samples:
        samples[0]['stop_required']=True
    for a,b in zip(samples,samples[1:]):
        if a['gear']!=b['gear']:
            b['stop_required']=True
    return samples


def _polygons(geom,vehicle,pose,body,header):
    base=vehicle.base_pose(pose)
    return [geom.Polygon(transform_rectangle(base,box)) for box in (body,header)]


def validate_candidate(samples, field, cfg, vehicle=None):
    """Conservative footprint check; crop test uses PRIOR cuts, never future cuts.

    Boundary bound covers only the declared interpolated candidate, not tracking
    error or dynamics. Crop sweeps use sampled hulls and assumed cutting geometry.
    """
    vehicle=vehicle or Vehicle();cfg.validate(vehicle);_,geom,union=_deps()
    if not all(s.get('gear') in (-1,1) and all(math.isfinite(s[k]) for k in ['x','y','yaw']) for s in samples):
        raise ValueError('INVALID_CANDIDATE_POSE_OR_GEAR')
    if not samples:
        raise ValueError('EMPTY_CANDIDATE')
    body=_body_box(vehicle);header=lift_envelope(vehicle)
    radius=max(math.hypot(x-vehicle.front_x,y) for box in [body,header] for x in box[:2] for y in box[2:])
    boundary=field.boundary
    min_sample=math.inf;min_bound=math.inf;outside=0;max_outside_area=0.;first_boundary=None
    previous=None;previous_margin=None;length=reverse=0.;max_curvature=0.;direction_failures=0
    first_pose=tuple(samples[0][k] for k in ['x','y','yaw'])
    initial=union(_polygons(geom,vehicle,first_pose,body,vehicle.header_rectangle(0))).intersection(field)
    cleared=initial;first_crop=None;crop_checked=0;potential=[]
    def cutter(p):
        x,y,a=p;u=vehicle.cutting_x-vehicle.front_x
        return [(x+u*math.cos(a)-b*math.sin(a),y+u*math.sin(a)+b*math.cos(a))
                for b in [vehicle.cutting_y-cfg.working_width_m/2,vehicle.cutting_y+cfg.working_width_m/2]]
    for i,s in enumerate(samples):
        pose=tuple(s[k] for k in ['x','y','yaw'])
        pieces=_polygons(geom,vehicle,pose,body,header)
        inside=all(field.covers(p) for p in pieces)
        margin=min(p.distance(boundary) for p in pieces) if inside else None
        if inside:
            min_sample=min(min_sample,margin)
        else:
            max_outside_area=max(max_outside_area,union(pieces).difference(field).area)
        outside+=int(not inside)
        bound=margin
        if previous is not None:
            old=tuple(previous[k] for k in ['x','y','yaw'])
            dx,dy=pose[0]-old[0],pose[1]-old[1];ds=math.hypot(dx,dy);da=_heading_delta(old[2],pose[2])
            length+=ds;reverse+=ds if previous['gear']<0 else 0.
            bound=(min(margin,previous_margin)-ds/2-2*radius*math.sin(abs(da)/4)
                   if margin is not None and previous_margin is not None else None)
            if ds>1e-7:
                max_curvature=max(max_curvature,abs(da)/ds)
                dot=dx*math.cos(old[2]+da/2)+dy*math.sin(old[2]+da/2)
                if dot*previous['gear'] < -.01*ds:
                    direction_failures+=1
            # A straight work section has a simple swept cutting strip.
            cut=geom.MultiPoint(cutter(old)+cutter(pose)).convex_hull
            is_cut=previous['gear']>0 and previous['kind']=='swath' and cut.area>0
            if is_cut:
                potential.append(cut.intersection(field))
            if first_crop is None:
                old_parts=_polygons(geom,vehicle,old,body,vehicle.header_rectangle(vehicle.header_up if previous['gear']<0 else 0))
                new_parts=_polygons(geom,vehicle,pose,body,vehicle.header_rectangle(vehicle.header_up if previous['gear']<0 else 0))
                # Forward body and reverse body+raised header must already be clear.
                for component in range(2 if previous['gear']<0 else 1):
                    swept=union([old_parts[component],new_parts[component]]).convex_hull.intersection(field)
                    uncut=swept.difference(cleared)
                    if uncut.area>1e-7:
                        first_crop=dict(sample=i,gear=previous['gear'],component='body' if component==0 else 'raised_header',
                                        uncut_overlap_m2=uncut.area,x=pose[0],y=pose[1])
                        break
                crop_checked+=1
                # Only after prior-clearance check may this interval cut new crop.
                if first_crop is None and is_cut:
                    cleared=union([cleared,cut.intersection(field)])
        if (bound is None or bound<cfg.boundary_clearance_m) and first_boundary is None:
            first_boundary=dict(sample=i,lower_bound_m=bound,x=pose[0],y=pose[1])
        if bound is not None:
            min_bound=min(min_bound,bound)
        previous=s;previous_margin=margin
    coverage=union(potential).difference(initial) if potential else geom.Polygon()
    denominator=field.area-initial.area
    return dict(field_area_m2=field.area,initial_vehicle_footprint_m2=initial.area,
                initial_reserved_headland_m2=0.0,initial_reserved_corridor_m2=0.0,
                initial_unharvested_area_m2=denominator,path_length_m=length,reverse_length_m=reverse,
                gear_changes=sum(a['gear']!=b['gear'] for a,b in zip(samples,samples[1:])),
                maximum_sampled_curvature_per_m=max_curvature,
                rear_joint_limit_satisfied=max_curvature<=1/vehicle.min_radius+1e-5,
                direction_heading_mismatches=direction_failures,
                minimum_sampled_clearance_m=None if outside else min_sample,
                interpolated_clearance_lower_bound_m=None if outside else min_bound,
                maximum_outside_footprint_area_m2=max_outside_area,
                outside_sample_count=outside,boundary_passed=first_boundary is None,first_boundary_violation=first_boundary,
                crop_sequence_passed_under_assumptions=first_crop is None,first_uncut_crop_violation=first_crop,
                crop_intervals_checked=crop_checked,potential_cut_area_m2=coverage.area,
                potential_coverage_fraction=coverage.area/denominator if denominator>0 else 0.,
                potential_uncovered_area_m2=max(0.,denominator-coverage.area),
                coverage_is_potential_not_executed=True,
                boundary_scope='linear-XY/shortest-yaw interpolation of modeled body and all-lift header rectangles',
                crop_scope='sampled convex sweeps; conservative full body projection; unconfirmed cutting line')


def build_candidate(boundary_geojson, cfg=None, vehicle=None):
    cfg=cfg or F2CConfig();vehicle=vehicle or Vehicle();cfg.validate(vehicle)
    f2c,geom,union=_deps();field=geom.shape(boundary_geojson)
    if field.geom_type!='Polygon' or not field.is_valid or field.is_empty or field.area<=0:
        raise ValueError('VALID_SINGLE_FIELD_POLYGON_REQUIRED')
    if not all(math.isfinite(v) for v in field.bounds) or field.area>1e6:
        raise ValueError('INVALID_OR_EXCESSIVE_FIELD')
    # Circular reference-domain inset bounds every body orientation. It is still
    # UNHARVESTED and does not create a free headland; edge coverage is reported.
    boxes=[_body_box(vehicle),lift_envelope(vehicle)]
    inset=max(math.hypot(x-vehicle.front_x,y) for box in boxes for x in box[:2] for y in box[2:])+cfg.boundary_clearance_m+.02
    domain=field.buffer(-inset,join_style=2)
    if domain.is_empty:
        return dict(status='NO_REFERENCE_DOMAIN',engine='Fields2Cover',version=f2c.__version__,executable=False,
                    reasons=['FIELD_TOO_SMALL_FOR_CONSERVATIVE_ORIENTATION_INDEPENDENT_INSET'],
                    scope='this conservative inset only; not a universal infeasibility proof',reference_inset_m=inset)
    pieces=[domain] if domain.geom_type=='Polygon' else list(domain.geoms)
    cells=f2c.Cells()
    for p in pieces:
        cells.addGeometry(_cell(f2c,p))
    # Keep named native objects alive through exporting all SWIG-owned results.
    decomp=f2c.DECOMP_Boustrophedon();decomposed=decomp.decompose(cells)
    generator=f2c.SG_BruteForce();angle=math.radians(cfg.swath_angle_deg)
    swaths_by_cells=generator.generateSwaths(angle,cfg.working_width_m*(1-cfg.overlap_fraction),decomposed)
    swath_lines=[]
    for i in range(swaths_by_cells.size()):
        group=swaths_by_cells[i]
        for j in range(group.size()):
            swath=group[j];a,b=swath.startPoint(),swath.endPoint()
            swath_lines.append([[a.getX(),a.getY()],[b.getX(),b.getY()]])
    if not swath_lines:
        raise ValueError('NO_FIELDS2COVER_SWATHS')
    robot=f2c.Robot(max(box[3]-box[2] for box in boxes),cfg.working_width_m)
    robot.setMinTurningRadius(cfg.turning_radius_m)
    path_planner=f2c.PP_PathPlanning();turn_planner=f2c.PP_ReedsSheppCurves()
    if decomposed.size()==1 and len(pieces)==1 and pieces[0].equals(pieces[0].convex_hull):
        order=f2c.RP_Boustrophedon();ordered=order.genSortedSwaths(swaths_by_cells[0])
        path=path_planner.planPath(robot,ordered,turn_planner)
        route_name='RP_Boustrophedon'
    else:
        route_planner=f2c.RP_RoutePlannerBase()
        route=route_planner.genRoute(cells,swaths_by_cells,False,1e-4,True,cfg.route_time_limit_s,False)
        path=path_planner.planPath(robot,route,turn_planner)
        route_name='RP_RoutePlannerBase/OR-tools'
    if path.size()==0:
        raise ValueError('EMPTY_FIELDS2COVER_PATH')
    native=[]
    for i in range(path.size()):
        state=path[i];point=state.point
        native.append(dict(x=point.getX(),y=point.getY(),yaw=state.angle,gear=int(state.dir),
                           kind='swath' if int(state.type)==int(f2c.PathSectionType_SWATH) else 'turn'))
    end=path.atEnd();last=native[-1]
    if math.hypot(end.getX()-last['x'],end.getY()-last['y'])>1e-8:
        native.append(dict(last,x=end.getX(),y=end.getY()))
    if not all(math.isfinite(s[k]) for s in native for k in ['x','y','yaw']):
        raise ValueError('NONFINITE_FIELDS2COVER_OUTPUT')
    samples=_sample_states(native,cfg.sample_spacing_m,cfg.max_samples)
    metrics=validate_candidate(samples,field,cfg,vehicle)
    reasons=[]
    if not metrics['boundary_passed']:reasons.append('BODY_OR_HEADER_BOUNDARY_CLEARANCE')
    if not metrics['crop_sequence_passed_under_assumptions']:reasons.append('UNCUT_CROP_UNDER_ASSUMED_CONTACT_GEOMETRY')
    if not metrics['rear_joint_limit_satisfied']:reasons.append('REAR_STEERING_LIMIT')
    if metrics['direction_heading_mismatches']:reasons.append('DIRECTION_HEADING_MISMATCH')
    return dict(status='CANDIDATE_REJECTED' if reasons else 'CANDIDATE_REQUIRES_VALIDATION',
                engine='Fields2Cover',version=f2c.__version__,pipeline=['DECOMP_Boustrophedon','SG_BruteForce',route_name,'PP_ReedsSheppCurves'],
                executable=False,reasons=reasons,execution_blockers=['CUTTING_AND_CROP_CONTACT_GEOMETRY_UNCONFIRMED',
                'INITIAL_POSE_AND_ENTRY_NOT_VALIDATED','VIRGIN_FIELD_OPENING_AND_FULL_EDGE_COVERAGE_NOT_SOLVED',
                'REVERSE_TRACKING_AND_DYNAMICS_NOT_VALIDATED'],
                reference='front_nonsteering_drive_axle',body_heading_preserved_in_reverse=True,
                config=asdict(cfg),reference_inset_m=inset,inset_is_initially_unharvested=True,
                field=boundary_geojson,decomposed_cells=int(decomposed.size()),swath_count=len(swath_lines),
                swaths=swath_lines,native_state_count=len(native),samples=samples,metrics=metrics)


def plan_request(request, cfg=None):
    f2c,_,_=_deps();cfg=cfg or F2CConfig(**request.get('config',{}));cfg.validate(Vehicle())
    if request.get('initial_crop_state','unharvested')!='unharvested' or request.get('initial_reserved_headland_m2',0)!=0:
        raise ValueError('THIS_ENTRY_REQUIRES_VIRGIN_FIELD_WITHOUT_PRECLEARED_HEADLAND')
    boundary=request.get('field_boundary')
    if boundary is None or request.get('boundary_confirmed') is not True:
        return dict(status='NEEDS_CONFIRMED_FIELD_BOUNDARY',engine='Fields2Cover',version=f2c.__version__,
                    executable=False,samples=[],source_map=request.get('source_map'),
                    reasons=['POINT_CLOUD_BOUNDS_ARE_NOT_A_FIELD_BOUNDARY'],config=asdict(cfg))
    result=build_candidate(boundary,cfg)
    result['source_map']=request.get('source_map');result['boundary_source']=request.get('boundary_source')
    return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--request',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args(argv);request_path=Path(args.request).resolve();request=json.loads(request_path.read_text())
    output=Path(args.output).resolve();source=request.get('source_map')
    if source and (output==Path(source).resolve() or Path(source).resolve() in output.parents):
        raise ValueError('OUTPUT_INSIDE_ORIGINAL_MAP_FORBIDDEN')
    if output.exists():raise FileExistsError('NEW_OUTPUT_DIRECTORY_REQUIRED')
    result=plan_request(request);output.mkdir(parents=True)
    (output/'candidate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','engine','version','executable']},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
