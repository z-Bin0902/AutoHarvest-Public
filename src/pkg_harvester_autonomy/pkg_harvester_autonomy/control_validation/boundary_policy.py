"""Part-wise boundary screening with conditional high body overhang.

The caller supplies conservative CONTINUOUS swept footprints and height bounds
in one common world frame, including pose/terrain uncertainty. This module does
not infer ridge height from a 2-D field outline and never grants crop clearance.
It is an opt-in geometric screen, not a replacement for the motion executor.
"""
from dataclasses import dataclass
import math


def boundary_contract():
    """User-confirmed semantics; numeric overhang budgets remain site-dependent."""
    return dict(
        preferred='whole vehicle stays inside the field with positive clearance',
        wheel_boundary_crossing_allowed=False,
        physical_contact_with_ridge_allowed=False,
        body_projection_crossing='limited high body overhang only',
        low_parts_and_header='must remain inside unless separately reviewed',
        max_overhang_m=None,
        height_requirement='verified local ridge/obstacle upper bound below body lower bound plus margin',
        height_unknown='retain as needs-height-evidence candidate; not cleared for execution',
        preference_order=['no body overhang','smaller overhang depth','smaller overhang area',
                          'shorter overhang duration','fewer reversals','shorter route'],
        crop_rule='unchanged: no body sweep over unharvested crop inside the field',
        original_field_polygon='immutable; never buffer outward for wheels or crop accounting')


@dataclass(frozen=True)
class BoundaryPolicy:
    # Explicit inputs, NOT field measurements or a user-approved default budget.
    max_overhang_m: float
    vertical_margin_m: float
    hard_part_margin_m: float = .1

    def validate(self):
        values = (self.max_overhang_m,self.vertical_margin_m,self.hard_part_margin_m)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('NONFINITE_BOUNDARY_POLICY')
        if self.max_overhang_m < 0 or min(values[1:]) <= 0:
            raise ValueError('INVALID_OVERHANG_BUDGET_OR_CLEARANCE')


@dataclass(frozen=True)
class SweptPart:
    name: str
    role: str  # wheel, low_body, header, high_body
    footprint: object
    lower_world_z_m: float = None


@dataclass(frozen=True)
class HeightEvidence:
    verified_zone: object
    upper_obstacle_world_z_m: float
    verified: bool = False


def evaluate_boundary(field, parts, policy, height_evidence=None):
    """Screen full swept components, retaining unknown-height candidates.

    Holes remain hard obstacles. The temporary positive buffer below is ONLY a
    high-body overhang limit; the field, wheel domain and crop state are never
    enlarged. All outputs remain non-executable and crop checks are independent.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    policy.validate()
    if field.geom_type != 'Polygon' or field.is_empty or not field.is_valid:
        raise ValueError('VALID_FIELD_POLYGON_REQUIRED')
    if not parts or len({p.name for p in parts}) != len(parts):
        raise ValueError('NONEMPTY_UNIQUE_PARTS_REQUIRED')
    if not any(p.role == 'wheel' for p in parts):
        raise ValueError('WHEEL_SWEEPS_REQUIRED')
    if height_evidence is not None:
        if not math.isfinite(height_evidence.upper_obstacle_world_z_m):
            raise ValueError('NONFINITE_OBSTACLE_HEIGHT')
        if height_evidence.verified_zone.is_empty or not height_evidence.verified_zone.is_valid:
            raise ValueError('VALID_HEIGHT_EVIDENCE_ZONE_REQUIRED')
    outer = Polygon(field.exterior)
    overhang_limit = outer.buffer(policy.max_overhang_m)
    failures,unknown,outside_parts = [],[],[]
    max_depth_upper = 0.
    for part in parts:
        shape = part.footprint
        if (part.role not in ('wheel','low_body','header','high_body') or
                shape.is_empty or not shape.is_valid or shape.geom_type not in ('Polygon','MultiPolygon') or
                not all(math.isfinite(v) for v in shape.bounds)):
            raise ValueError('INVALID_SWEPT_PART')
        if part.lower_world_z_m is not None and not math.isfinite(part.lower_world_z_m):
            raise ValueError('NONFINITE_BODY_HEIGHT')
        if part.role != 'high_body':
            if not field.covers(shape) or shape.distance(field.boundary) < policy.hard_part_margin_m:
                failures.append(dict(part=part.name,reason='HARD_PART_BOUNDARY_CLEARANCE'))
            continue
        # High overhang permission is for the exterior ridge, never interior holes.
        if any(shape.intersects(Polygon(ring)) for ring in field.interiors):
            failures.append(dict(part=part.name,reason='INTERIOR_OBSTACLE'))
            continue
        if field.covers(shape) and shape.distance(field.boundary) > 1e-9:
            continue
        if not overhang_limit.covers(shape):
            failures.append(dict(part=part.name,reason='OVERHANG_BUDGET_EXCEEDED'))
            continue
        outside = shape.difference(outer)
        # Include contact with the projected line when selecting height evidence.
        crossing = shape.difference(outer.buffer(-1e-8))
        outside_parts.append(outside)
        lo,hi = 0.,policy.max_overhang_m
        if not outside.is_empty:
            for _ in range(18):
                mid = (lo+hi)/2
                if outer.buffer(mid).covers(shape):
                    hi = mid
                else:
                    lo = mid
            max_depth_upper = max(max_depth_upper,hi)
        evidence = height_evidence
        if (evidence is None or not evidence.verified or part.lower_world_z_m is None or
                not evidence.verified_zone.covers(crossing)):
            unknown.append(dict(part=part.name,reason='LOCAL_HEIGHT_EVIDENCE_REQUIRED'))
        elif part.lower_world_z_m-evidence.upper_obstacle_world_z_m < policy.vertical_margin_m:
            failures.append(dict(part=part.name,reason='RIDGE_VERTICAL_CLEARANCE'))
    status = ('REJECTED' if failures else 'NEEDS_HEIGHT_EVIDENCE' if unknown else
              'CONDITIONAL_OVERHANG_GEOMETRY_PASSED' if outside_parts else 'INSIDE_GEOMETRY_PASSED')
    return dict(status=status,executable=False,failures=failures,unknown=unknown,
                uses_projected_boundary=bool(outside_parts),
                overhang_depth_upper_bound_m=max_depth_upper,
                overhang_area_m2=unary_union(outside_parts).area if outside_parts else 0.,
                crop_sequence_checked=False,
                scope='boundary geometry only; requires complete continuous component sweeps and common-frame height bounds')


def boundary_preference(result):
    """No-overhang wins before efficiency; rejected/unknown candidates cannot win."""
    if result['status'] not in ('INSIDE_GEOMETRY_PASSED','CONDITIONAL_OVERHANG_GEOMETRY_PASSED'):
        return None
    return (int(result['uses_projected_boundary']),result['overhang_depth_upper_bound_m'],
            result['overhang_area_m2'])
