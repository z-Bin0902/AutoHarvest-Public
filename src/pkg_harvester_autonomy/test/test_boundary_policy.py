"""Synthetic boundary/height fixtures; no claim about measured September terrain."""
import pytest
from shapely.geometry import Polygon, box
from pkg_harvester_autonomy.control_validation.boundary_policy import (
    BoundaryPolicy,SweptPart,HeightEvidence,evaluate_boundary,boundary_preference,boundary_contract)


FIELD = box(0,0,20,20)
# Illustrative test thresholds only, not a field-approved budget or ridge height.
POLICY = BoundaryPolicy(max_overhang_m=.15,vertical_margin_m=.10)
WHEELS = SweptPart('all_wheels','wheel',box(.2,2,3,5))
BODY = SweptPart('upper_body','high_body',box(-.10,2,3,5),1.20)
HEIGHT = HeightEvidence(box(-1,0,1,20),.40,verified=True)


def test_confirmed_high_overhang_does_not_expand_field_or_clear_crops():
    before = FIELD.wkb
    result = evaluate_boundary(FIELD,[WHEELS,BODY],POLICY,HEIGHT)
    assert result['status'] == 'CONDITIONAL_OVERHANG_GEOMETRY_PASSED'
    assert .10 <= result['overhang_depth_upper_bound_m'] < .10001
    assert result['overhang_area_m2'] == pytest.approx(.30)
    assert FIELD.wkb == before
    assert not result['crop_sequence_checked'] and not result['executable']


@pytest.mark.parametrize('x0',[-.001,0,.05])
def test_tires_remain_hard_even_when_body_clearance_is_verified(x0):
    wheel = SweptPart('wheel','wheel',box(x0,2,2,5))
    result = evaluate_boundary(FIELD,[wheel,BODY],POLICY,HEIGHT)
    assert result['status'] == 'REJECTED'
    assert result['failures'][0]['reason'] == 'HARD_PART_BOUNDARY_CLEARANCE'
    assert boundary_preference(result) is None


@pytest.mark.parametrize('evidence',[None,HeightEvidence(box(-1,0,1,20),.40),
    HeightEvidence(box(-1,0,1,1),.40,True)])
def test_unknown_or_wrong_location_height_cannot_approve_overhang(evidence):
    result = evaluate_boundary(FIELD,[WHEELS,BODY],POLICY,evidence)
    assert result['status'] == 'NEEDS_HEIGHT_EVIDENCE'
    assert boundary_preference(result) is None


def test_unknown_body_lower_bound_requires_evidence():
    body = SweptPart('upper_body','high_body',BODY.footprint)
    assert evaluate_boundary(FIELD,[WHEELS,body],POLICY,HEIGHT)['status'] == 'NEEDS_HEIGHT_EVIDENCE'


@pytest.mark.parametrize('role',['low_body','header'])
def test_other_components_are_not_implicitly_granted_overhang(role):
    body = SweptPart('component',role,BODY.footprint,1.20)
    result = evaluate_boundary(FIELD,[WHEELS,body],POLICY,HEIGHT)
    assert result['status'] == 'REJECTED'


def test_low_clearance_or_excessive_reach_is_rejected():
    low = SweptPart('body','high_body',BODY.footprint,.45)
    result = evaluate_boundary(FIELD,[WHEELS,low],POLICY,HEIGHT)
    assert result['failures'][0]['reason'] == 'RIDGE_VERTICAL_CLEARANCE'
    wide = SweptPart('body','high_body',box(-.2,2,3,5),1.20)
    result = evaluate_boundary(FIELD,[WHEELS,wide],POLICY,HEIGHT)
    assert result['failures'][0]['reason'] == 'OVERHANG_BUDGET_EXCEEDED'


def test_holes_cannot_be_reclassified_as_low_exterior_ridge():
    field = Polygon(FIELD.exterior.coords,holes=[box(8,8,10,10).exterior.coords])
    body = SweptPart('body','high_body',box(8,8,9,9),1.20)
    result = evaluate_boundary(field,[WHEELS,body],POLICY,HeightEvidence(FIELD,.1,True))
    assert result['failures'][0]['reason'] == 'INTERIOR_OBSTACLE'


def test_no_overhang_is_preferred_before_shorter_route():
    inside = SweptPart('body','high_body',box(.2,2,3,5),1.20)
    a = evaluate_boundary(FIELD,[WHEELS,inside],POLICY)
    b = evaluate_boundary(FIELD,[WHEELS,BODY],POLICY,HEIGHT)
    assert boundary_preference(a) < boundary_preference(b)
    contract = boundary_contract()
    assert contract['max_overhang_m'] is None
    assert not contract['wheel_boundary_crossing_allowed']
    assert not contract['physical_contact_with_ridge_allowed']


def test_wheel_sweep_cannot_be_omitted():
    with pytest.raises(ValueError,match='WHEEL_SWEEPS_REQUIRED'):
        evaluate_boundary(FIELD,[BODY],POLICY,HEIGHT)
