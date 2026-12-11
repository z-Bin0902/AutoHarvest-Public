"""Contracts that prevent a wheeled-reference or gauge regression."""
import math
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from pkg_harvester_autonomy.control_validation.tracked_vehicle import TrackedVehicle


def test_shipped_description_matches_parameter_source():
    description=Path(__file__).resolve().parents[2]/'pkg_harvester_description'
    vehicle=TrackedVehicle()
    actual=ET.fromstring((description/'urdf/harvester_tracked.urdf').read_text())
    assert ET.tostring(actual)==ET.tostring(ET.fromstring(vehicle.urdf()))
    assert json.loads((description/'config/tracked_dimensions.json').read_text())==vehicle.metadata()


def test_user_dimensions_and_urdf_share_the_same_footprints():
    vehicle=TrackedVehicle()
    root=ET.fromstring(vehicle.urdf())
    bounds={}
    for name in vehicle.rectangles():
        joint=next(j for j in root.findall('joint') if j.find('child').get('link')==name)
        x,y,_=map(float,joint.find('origin').get('xyz').split())
        visual=root.find(f"link[@name='{name}']/visual/geometry/box").get('size')
        collision=root.find(f"link[@name='{name}']/collision/geometry/box").get('size')
        assert visual==collision
        length,width,_=map(float,collision.split())
        bounds[name]=(x-length/2,x+length/2,y-width/2,y+width/2)
        assert bounds[name]==pytest.approx(vehicle.rectangles()[name])
    # Single measured source (tracked_measured.json, 2026-10-30 sheet): gauge 1.68 m.
    assert max(b[1] for b in bounds.values())-min(b[0] for b in bounds.values())==pytest.approx(5.54)
    assert bounds['header'][2:]==pytest.approx((-1.6,1.8))
    assert bounds['body'][2:]==pytest.approx((-1.35,1.55))
    assert (bounds['left_track'][2]+bounds['left_track'][3])/2-(bounds['right_track'][2]+bounds['right_track'][3])/2==pytest.approx(1.68)
    assert bounds['left_track'][3]-bounds['right_track'][2]==pytest.approx(2.28)
    assert bounds['left_track'][1]-bounds['left_track'][0]==pytest.approx(2.05)
    assert bounds['left_track'][3]-bounds['left_track'][2]==pytest.approx(.6)
    assert vehicle.cutting_width==pytest.approx(2.88) and vehicle.track_gauge==pytest.approx(1.68)
    assert root.find('ros2_control') is None


@pytest.mark.parametrize('linear,angular,expected',[
    (1.,0.,(1.,1.)),(1.,1/3,(1-.28,1+.28)),
    (1.,-1/3,(1+.28,1-.28)),
    (-1.,-1/3,(-1+.28,-1-.28)),(0.,0.,(0.,0.))])
def test_left_right_order_forward_reverse_and_stop(linear,angular,expected):
    vehicle=TrackedVehicle()
    tracks=vehicle.track_speeds(linear,angular)
    assert tracks==pytest.approx(expected)
    assert vehicle.twist(*tracks)==pytest.approx((linear,angular))


@pytest.mark.parametrize('linear,angular',[(0.,.1),(1.,.34),(-1.,.34),(float('nan'),0.)])
def test_pivot_and_radius_below_three_metres_are_rejected(linear,angular):
    with pytest.raises(ValueError):TrackedVehicle().track_speeds(linear,angular)


def test_track_integration_turns_about_the_contact_centre():
    vehicle=TrackedVehicle()
    left,right=vehicle.track_speeds(.6,.2)
    v,w=vehicle.twist(left,right)
    x=y=yaw=0.
    dt=.001
    for _ in range(10000):
        x+=v*math.cos(yaw+w*dt/2)*dt
        y+=v*math.sin(yaw+w*dt/2)*dt
        yaw+=w*dt
    assert (x,y,yaw)==pytest.approx((3*math.sin(2),3*(1-math.cos(2)),2),abs=1e-7)
