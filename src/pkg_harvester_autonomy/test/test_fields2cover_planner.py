import json
import math
import pytest
from shapely.geometry import Polygon, mapping
from pkg_harvester_autonomy.fields2cover_planner import (
    F2CConfig, build_candidate, plan_request, validate_candidate, _sample_states, main)
from pkg_harvester_autonomy.control_validation.vehicle import Vehicle

RECT=mapping(Polygon([(0,0),(80,0),(80,40),(0,40)]))

def test_real_fields2cover_reeds_shepp_and_nonsteering_reference():
    result=build_candidate(RECT)
    assert result['engine']=='Fields2Cover' and result['version'].startswith('2.1.')
    assert result['swath_count']>1 and result['native_state_count']>100
    assert result['pipeline'][-1]=='PP_ReedsSheppCurves'
    assert result['metrics']['reverse_length_m']>0
    assert result['metrics']['gear_changes']>0
    assert result['metrics']['direction_heading_mismatches']==0
    assert not result['executable']
    assert result['reference']=='front_nonsteering_drive_axle'
    assert all(s['stop_required'] for a,s in zip(result['samples'],result['samples'][1:]) if a['gear']!=s['gear'])


def test_concave_field_uses_native_decomposition_and_route_planner():
    field=mapping(Polygon([(0,0),(80,0),(80,30),(40,30),(40,60),(0,60)]))
    r=build_candidate(field,F2CConfig(sample_spacing_m=.05))
    assert r['decomposed_cells']>=1
    assert r['metrics']['field_area_m2']==pytest.approx(3600.)
    assert 'RP_RoutePlannerBase/OR-tools' in r['pipeline']
    assert not r['executable']


def test_missing_boundary_does_not_use_point_cloud_bounds():
    r=plan_request({'source_map':'/unchanged/original','bounds':[[0,0],[100,100]],'field_boundary':None})
    assert r['status']=='NEEDS_CONFIRMED_FIELD_BOUNDARY'
    assert r['samples']==[] and not r['executable']


def test_unconfirmed_polygon_is_not_accepted_as_field():
    r=plan_request({'field_boundary':RECT,'boundary_confirmed':False})
    assert r['status']=='NEEDS_CONFIRMED_FIELD_BOUNDARY'

@pytest.mark.parametrize('change',[{'boundary_clearance_m':0},{'turning_radius_m':1},{'overlap_fraction':1}])
def test_invalid_geometry_parameters(change):
    with pytest.raises(ValueError):F2CConfig(**change).validate(Vehicle())


def test_invalid_self_intersecting_field_rejected():
    with pytest.raises(ValueError,match='VALID_SINGLE_FIELD_POLYGON'):
        build_candidate({'type':'Polygon','coordinates':[[[0,0],[20,20],[20,0],[0,20],[0,0]]]})


def test_inset_never_creates_preharvested_headland():
    p=Polygon(RECT['coordinates'][0]);a={'x':10.,'y':10.,'yaw':0.,'gear':1,'kind':'swath'};b=dict(a,x=20.)
    points=_sample_states([a,b],.05,1000)
    r=validate_candidate(points,p,F2CConfig())
    assert r['initial_reserved_headland_m2']==0
    assert r['initial_reserved_corridor_m2']==0
    assert r['initial_unharvested_area_m2']==pytest.approx(p.area-r['initial_vehicle_footprint_m2'])
    assert not r['crop_sequence_passed_under_assumptions']
    assert r['first_uncut_crop_violation']['sample']<len(points)-1
    assert r['potential_cut_area_m2']>0  # Future cuts cannot legalize earlier motion.


def test_boundary_touching_is_rejected_even_without_crossing():
    a={'x':20.,'y':1.362959,'yaw':0.,'gear':1,'kind':'swath'}
    r=validate_candidate([a],Polygon(RECT['coordinates'][0]),F2CConfig())
    assert r['outside_sample_count']==0
    assert r['minimum_sampled_clearance_m']==pytest.approx(0,abs=1e-8)
    assert not r['boundary_passed']


def test_hole_is_not_filled_by_outer_bbox():
    field=Polygon([(0,0),(80,0),(80,60),(0,60)],holes=[[(20,20),(30,20),(30,30),(20,30)]])
    a={'x':25.,'y':25.,'yaw':0.,'gear':1,'kind':'swath'}
    r=validate_candidate([a],field,F2CConfig())
    assert r['outside_sample_count']==1 and not r['boundary_passed']
    assert r['minimum_sampled_clearance_m'] is None
    assert r['maximum_outside_footprint_area_m2']>0
    json.dumps(r,allow_nan=False)


def test_reverse_does_not_add_harvest_or_flip_body_heading():
    a={'x':20.,'y':20.,'yaw':0.,'gear':-1,'kind':'swath'};b=dict(a,x=19.)
    points=_sample_states([a,b],.05,1000)
    r=validate_candidate(points,Polygon(RECT['coordinates'][0]),F2CConfig())
    assert r['potential_cut_area_m2']==0
    assert r['reverse_length_m']==pytest.approx(1.)
    assert r['direction_heading_mismatches']==0
    assert all(p['yaw']==0 for p in points)


def test_output_inside_source_map_is_forbidden(tmp_path):
    original=tmp_path/'map';original.mkdir()
    request=tmp_path/'request.json';request.write_text(json.dumps({'source_map':str(original)}))
    with pytest.raises(ValueError,match='OUTPUT_INSIDE_ORIGINAL_MAP'):
        main(['--request',str(request),'--output',str(original/'derived')])
    assert list(original.iterdir())==[]


def test_precleared_headland_request_rejected():
    with pytest.raises(ValueError,match='VIRGIN_FIELD'):
        plan_request({'initial_reserved_headland_m2':100})


def test_small_domain_limit_is_not_universal_impossibility():
    r=build_candidate(mapping(Polygon([(0,0),(5,0),(5,5),(0,5)])))
    assert r['status']=='NO_REFERENCE_DOMAIN'
    assert 'not a universal' in r['scope'] and not r['executable']


def test_sharp_heading_change_exceeds_actual_rear_steering_limit():
    a={'x':20.,'y':20.,'yaw':0.,'gear':1,'kind':'turn'}
    b=dict(a,x=20.1,yaw=.5)
    r=validate_candidate([a,b],Polygon(RECT['coordinates'][0]),F2CConfig())
    assert r['maximum_sampled_curvature_per_m']==pytest.approx(5.)
    assert not r['rear_joint_limit_satisfied']
