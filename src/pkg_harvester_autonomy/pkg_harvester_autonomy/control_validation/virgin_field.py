"""Main-vehicle audit of the existing no-headland opening template.

No reserved headland or empty side corridor. The only initial empty area is
the body's and lowered header's actual declared footprint. F is the front,
non-steering axle. Crop checks retain the baseline's cell-centre approximation;
boundary checks evaluate continuous primitive extrema, including between samples.
This module does not certify a route for the forward-only ROS executor.
"""
from dataclasses import asdict, dataclass
import math

from .vehicle import Vehicle, transform_rectangle
from pkg_harvester_autonomy.reversible_coverage_demo import propagate, turn_controls


@dataclass(frozen=True)
class VirginConfig:
    length: float = 80.0
    width: float = 23.5
    origin_x: float = -20.0
    origin_y: float = -1.425
    angle: float = 0.0
    radius: float = 6.5
    safety_margin: float = 0.1
    overlap: float = 0.1
    crop_resolution: float = 0.05
    sample_spacing: float = 0.025

    def validate(self, vehicle):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('NONFINITE_FIELD')
        if min(self.length, self.width, self.radius, self.crop_resolution,
               self.sample_spacing, self.safety_margin) <= 0:
            raise ValueError('POSITIVE_CLEARANCE_REQUIRED: touching the field edge is forbidden')
        if not 0 <= self.overlap < 0.5:
            raise ValueError('INVALID_OVERLAP')
        if self.radius < vehicle.min_radius:
            raise ValueError('STEERING_LIMIT')
        if self.crop_resolution > .1 or self.sample_spacing > .05:
            raise ValueError('COARSE_CROP_CHECK')
        if math.ceil(self.length/self.crop_resolution)*math.ceil(self.width/self.crop_resolution) > 2_000_000:
            raise ValueError('CROP_GRID_TOO_LARGE')


def front_box(vehicle, box):
    return (box[0]-vehicle.front_x, box[1]-vehicle.front_x, box[2], box[3])


def lift_envelope(vehicle):
    """Union box over the entire declared lift interval, not just its endpoints."""
    xs = []
    for x in (1.1326-3.8451/2, 1.1326+3.8451/2):
        for z in (-.4061-1.8424/2, -.4061+1.8424/2):
            angles = [0.0, vehicle.header_up]
            phase = math.atan2(-z, x)
            for n in range(-2, 3):
                a = phase+n*math.pi
                if 0 <= a <= vehicle.header_up:
                    angles.append(a)
            xs.extend(.94676+x*math.cos(a)-z*math.sin(a) for a in angles)
    return min(xs), max(xs), -1.26225, 1.72705


def primitive_clearance(pose, distance, curvature, box, cfg):
    """Asymmetric-rectangle extension of reversible_demo.swept_clearance.

    Poses and boxes are relative to F in field-local coordinates. For each
    corner, inspect both endpoints and every x/y stationary point on the arc.
    """
    poses = [pose, propagate(pose, distance, curvature)]
    if abs(curvature) >= 1e-12:
        lo, hi = sorted((pose[2], poses[-1][2]))
        for a in box[:2]:
            for b in box[2:]:
                for phase in (math.atan2(1/curvature-b, a),
                              math.atan2(-a, 1/curvature-b)):
                    for n in range(math.ceil((lo-phase)/math.pi),
                                   math.floor((hi-phase)/math.pi)+1):
                        angle = phase+n*math.pi
                        poses.append(propagate(pose, (angle-pose[2])/curvature, curvature))
    return min(min(x, cfg.length-x, y, cfg.width-y)
               for p in poses for x, y in transform_rectangle(p, box))


def template_geometry(cfg, vehicle):
    body = front_box(vehicle, vehicle.body_rectangle())
    header = front_box(vehicle, lift_envelope(vehicle))
    reach = max(abs(body[2]), abs(body[3]), abs(header[2]), abs(header[3]))
    front = max(body[1], header[1])
    margin = math.hypot(cfg.radius+reach, front)-cfg.radius+cfg.safety_margin
    start = (-min(body[0], header[0])+cfg.safety_margin, margin, 0.0)
    spacing = vehicle.cutting_width*(1-cfg.overlap)
    return dict(body=body, header=header, margin=margin, start=start,
                front=front+cfg.safety_margin, spacing=spacing,
                minimum_template_span=2*(margin+spacing+cfg.radius)+vehicle.cutting_width)


def preflight(cfg=None, vehicle=None):
    """Cheap necessary checks. Failure is for this template/model, not all paths."""
    cfg, vehicle = cfg or VirginConfig(), vehicle or Vehicle()
    cfg.validate(vehicle)
    geometry = template_geometry(cfg, vehicle)
    body = vehicle.body_rectangle()
    cut = (vehicle.cutting_y-vehicle.cutting_width/2,
           vehicle.cutting_y+vehicle.cutting_width/2)
    gaps = dict(right=max(0.0, cut[0]-body[2]), left=max(0.0, body[3]-cut[1]))
    reasons = []
    if max(gaps.values()) > 0:
        reasons.append('OPENING_STRIP_NARROWER_THAN_BODY_PROJECTION')
    if min(cfg.length, cfg.width) <= geometry['minimum_template_span']:
        reasons.append('FIELD_TOO_SMALL_FOR_EXISTING_TWO_LAP_TEMPLATE')
    return dict(scenario='initially_unharvested_field', reference='front_drive_axle',
                initial_reserved_headland_area_m2=0.0, initial_reserved_corridor_area_m2=0.0,
                initial_empty_policy='only initial body and lowered-header footprints',
                boundary_contact_allowed=False, required_clearance_m=cfg.safety_margin,
                template_necessary_checks_passed=not reasons, reasons=reasons,
                body_projection_width_m=body[3]-body[2], cutting_width_m=vehicle.cutting_width,
                cutting_line_is_assumed=True, uncovered_body_side_m=gaps,
                minimum_template_span_m=geometry['minimum_template_span'],
                executable=False,
                execution_blockers=['NO_CERTIFIED_MAIN_VEHICLE_VIRGIN_FIELD_ROUTE',
                                    'REVERSE_FOLLOWPATH_EXECUTION_NOT_VALIDATED'],
                scope='conservative projection and existing template; not a universal impossibility proof')


class PlanRejected(ValueError):
    def __init__(self, reason, **evidence):
        super().__init__(reason)
        self.evidence = dict(reason=reason, **evidence)


class VirginScene:
    """Reuse no_headland_demo's raster and primitive helpers with main geometry."""
    def __init__(self, cfg=None, vehicle=None, start=None):
        import numpy as np
        self.cfg, self.vehicle = cfg or VirginConfig(), vehicle or Vehicle()
        self.cfg.validate(self.vehicle)
        self.geometry = template_geometry(self.cfg, self.vehicle)
        self.pose = tuple(start or self.geometry['start'])
        self.body = self.geometry['body']
        self.header = front_box(self.vehicle, self.vehicle.header_rectangle(0))
        self.raised = front_box(self.vehicle, self.vehicle.header_rectangle(self.vehicle.header_up))
        self.boundary_header = self.geometry['header']
        self.check_boundary(self.pose, 0, 0, 'initial')
        c = self.cfg
        self.xs = np.arange(c.crop_resolution/2, c.length, c.crop_resolution)
        self.ys = np.arange(c.crop_resolution/2, c.width, c.crop_resolution)
        self.first_cut = np.full((len(self.ys), len(self.xs)), -1, dtype=np.int32)
        # No bounding rectangle of the combined components and no side corridors.
        for poly in self.components(self.pose):
            iy, ix = self.cells(poly)
            self.first_cut[iy, ix] = 0
        self.initial_clear = int(np.count_nonzero(self.first_cut == 0))
        self.samples, self.segments = [], []
        self.distance = 0.0
        self.clearances = []
        self.add_sample(0, 0, 'initial', True)

    def cells(self, polygon):
        from pkg_harvester_autonomy.no_headland_demo import Scene
        return Scene.cells(self, polygon)

    def components(self, pose, reverse=False):
        return [transform_rectangle(pose, self.body),
                transform_rectangle(pose, self.raised if reverse else self.header)]

    def cutter(self, pose):
        v = self.vehicle
        x, y, a = pose
        u = v.cutting_x-v.front_x
        return [(x+u*math.cos(a)-b*math.sin(a), y+u*math.sin(a)+b*math.cos(a))
                for b in (v.cutting_y-v.cutting_width/2, v.cutting_y+v.cutting_width/2)]

    def check_boundary(self, pose, distance, curvature, phase):
        margins = {name: primitive_clearance(pose, distance, curvature, box, self.cfg)
                   for name, box in [('body', self.body), ('header_all_lift_angles', self.boundary_header)]}
        if min(margins.values()) < self.cfg.safety_margin-1e-9:
            raise PlanRejected('BOUNDARY_CLEARANCE', phase=phase, margins_m=margins,
                               required_m=self.cfg.safety_margin)
        return margins

    def add_sample(self, gear, curvature, phase, stop=False):
        import numpy as np
        joints = self.vehicle.joint_angles(curvature)
        self.samples.append(dict(x=self.pose[0], y=self.pose[1], yaw=self.pose[2],
                                 s_m=self.distance, gear=gear, curvature=curvature,
                                 rear_joint_right_rad=joints[0], rear_joint_left_rad=joints[1],
                                 rear_wheel_yaw_right_rad=-joints[0], rear_wheel_yaw_left_rad=-joints[1],
                                 phase=phase, stop_required=stop,
                                 speed_mps=0.0 if stop else (.3 if gear > 0 else -.15),
                                 harvested_cells=int(np.count_nonzero((self.first_cut > 0) &
                                                       (self.first_cut < len(self.samples)+1)))))

    def move(self, distance, curvature=0.0, phase='opening'):
        import numpy as np
        from pkg_harvester_autonomy.no_headland_demo import convex_hull
        if not all(math.isfinite(v) for v in (distance, curvature)):
            raise ValueError('NONFINITE_PRIMITIVE')
        if abs(distance) < 1e-10:
            return
        if abs(curvature) > 1/self.cfg.radius+1e-10:
            raise ValueError('STEERING_LIMIT')
        margins = self.check_boundary(self.pose, distance, curvature, phase)
        gear = 1 if distance > 0 else -1
        if self.samples[-1]['gear'] not in (0, gear):
            self.samples[-1].update(stop_required=True, speed_mps=0.0)
        self.add_sample(gear, curvature, phase, self.samples[-1]['stop_required'])
        first = len(self.samples)-1
        n = max(1, math.ceil(abs(distance)/self.cfg.sample_spacing))
        start = self.pose
        for i in range(1, n+1):
            newpose = propagate(start, distance*i/n, curvature)
            old, new = self.components(self.pose, gear < 0), self.components(newpose, gear < 0)
            index = len(self.samples)
            # Check PRIOR harvest only, never future or even this interval's cuts.
            # Convex swept hull + cell centres remain a documented approximation.
            for component in range(2 if gear < 0 else 1):
                iy, ix = self.cells(convex_hull(old[component]+new[component]))
                blocked = (self.first_cut[iy, ix] < 0) | (self.first_cut[iy, ix] >= index)
                if np.any(blocked):
                    j = int(np.flatnonzero(blocked)[0])
                    raise PlanRejected('UNCUT_CROP', phase=phase, gear=gear,
                                       component='body' if component == 0 else 'raised_header',
                                       attempted_pose=list(newpose),
                                       crop_xy=[float(self.xs[ix[j]]), float(self.ys[iy[j]])],
                                       accepted_prefix_m=self.distance, sample_index=index)
            if gear > 0:
                iy, ix = self.cells(convex_hull(self.cutter(self.pose)+self.cutter(newpose)))
                fresh = self.first_cut[iy, ix] < 0
                self.first_cut[iy[fresh], ix[fresh]] = index
            self.pose = newpose
            self.distance += abs(distance)/n
            self.add_sample(gear, curvature, phase)
        self.segments.append(dict(first=first, last=len(self.samples)-1, gear=gear,
                                  curvature=curvature, signed_length_m=distance, phase=phase,
                                  boundary_clearance_m=margins))
        self.clearances.append(margins)

    def straight_to(self, value, axis, phase):
        from pkg_harvester_autonomy.no_headland_demo import Scene
        return Scene.straight_to(self, value, axis, phase)


def opening_template(scene):
    """Same two perimeter passes then reversible interior rows as no_headland_demo.

    Path offsets leave UNHARVESTED crops outside them; they do not clear land.
    """
    c, g = scene.cfg, scene.geometry
    r, spacing, m, front = c.radius, g['spacing'], g['margin'], g['front']
    for lap in range(2):
        margin = m+lap*spacing
        phase = f'opening_{lap+1}'
        for axis, limit, turn_start in (
                (0, c.length-front, c.length-margin-r),
                (1, c.width-front, c.width-margin-r),
                (0, front, margin+r), (1, front, margin+r)):
            scene.straight_to(limit, axis, phase)
            scene.straight_to(turn_start, axis, phase)
            scene.move(math.pi*r/2, 1/r, phase)
        if lap == 0:
            a = math.acos(1-spacing/(2*r))
            scene.move(r*a, 1/r, 'open_next_band')
            scene.move(r*a, -1/r, 'open_next_band')
    margin = m+spacing
    xlo, xhi = margin+r/2, c.length-margin-r/2
    scene.straight_to(xhi, 0, 'interior_entry')
    count = math.ceil((c.width-2*margin)/spacing)
    gap = (c.width-2*margin)/count
    for row in range(count):
        for distance, curvature in turn_controls(gap, r, 1 if row % 2 == 0 else -1):
            scene.move(distance, curvature, 'interior_turn')
        scene.straight_to(xlo if row % 2 == 0 else xhi, 0, 'interior_harvest')


def audit(cfg=None, vehicle=None):
    import numpy as np
    cfg, vehicle = cfg or VirginConfig(), vehicle or Vehicle()
    check = preflight(cfg, vehicle)
    scene = VirginScene(cfg, vehicle)
    failure = None
    try:
        if check['template_necessary_checks_passed']:
            opening_template(scene)
        else:
            # Read-only geometric witness: do not supply this prefix to an executor.
            scene.straight_to(cfg.length-scene.geometry['front'], 0, 'first_opening_probe')
    except PlanRejected as exc:
        failure = exc.evidence
    scene.samples[-1].update(stop_required=True, speed_mps=0.0)
    harvested = int(np.count_nonzero((scene.first_cut > 0) & (scene.first_cut < len(scene.samples))))
    cells = int(scene.first_cut.size-scene.initial_clear)
    rejected = bool(check['reasons'] or failure)
    body_margin = primitive_clearance(scene.geometry['start'], 0, 0, scene.body, cfg)
    header_margin = primitive_clearance(scene.geometry['start'], 0, 0, scene.boundary_header, cfg)
    reverse = 0.0
    for a, b in zip(scene.samples, scene.samples[1:]):
        ds = (b['s_m']-a['s_m'])*b['gear']
        pose = tuple(a[k] for k in ('x','y','yaw'))
        body_margin = min(body_margin, primitive_clearance(pose, ds, b['curvature'], scene.body, cfg))
        header_margin = min(header_margin, primitive_clearance(pose, ds, b['curvature'], scene.boundary_header, cfg))
        reverse += max(0.0, -ds)
    metrics = dict(decision='REJECTED' if rejected else 'GEOMETRY_CANDIDATE_ONLY',
                   executable=False, complete_harvest=False, whole_field_area_m2=cfg.length*cfg.width,
                   crop_denominator_m2=cells*cfg.crop_resolution**2,
                   initial_empty_area_m2=scene.initial_clear*cfg.crop_resolution**2,
                   initial_reserved_headland_area_m2=0, initial_reserved_corridor_area_m2=0,
                   diagnostic_prefix_m=scene.distance,
                   harvested_prefix_area_m2=harvested*cfg.crop_resolution**2,
                   remaining_crop_area_m2=(cells-harvested)*cfg.crop_resolution**2,
                   repeated_area_m2=None, accepted_mission_path_length_m=None,
                   reverse_distance_m=reverse,
                   gear_changes=sum(a['gear'] != b['gear'] for a,b in zip(scene.samples,scene.samples[1:]) if a['gear'] != 0),
                   radius_limit_m=cfg.radius, failure=failure,
                   prefix_continuous_boundary_clearance_m=dict(body=body_margin, header=header_margin),
                   boundary_certificate_scope='diagnostic prefix and modeled rectangles only; no approved mission',
                   crop_model='cell-centre raster + sampled convex sweeps; not continuous crop proof',
                   dynamics_validated=False, tracking_rmse_m=None, tracking_p95_m=None,
                   tracking_max_m=None, completion_time_s=None)
    return dict(config=asdict(cfg), vehicle=asdict(vehicle), preflight=check, metrics=metrics,
                body_box_front=scene.body, header_box_front=scene.header,
                samples=scene.samples, segments=scene.segments,
                crop=dict(nx=len(scene.xs), ny=len(scene.ys), first_cut=scene.first_cut.ravel().tolist()))
