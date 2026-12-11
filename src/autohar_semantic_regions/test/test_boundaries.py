import numpy as np
from autohar_semantic_regions.boundary_graph import protected_components
from autohar_semantic_regions.work_area import surface_features,checked_settings,regional_evidence
from autohar_semantic_regions.temporal import TemporalClasses
from autohar_semantic_regions.core import UNKNOWN
from test_work_area import features


def surface(step=0.):
    x,y=np.meshgrid(np.arange(1.025,8,.05),np.arange(-3.975,4,.05))
    x=x.ravel();y=y.ravel()
    return np.column_stack((x,y,np.where(y<0,0.,step)))


def test_cannot_link_survives_alternative_path_around_a_cut():
    edges=np.array([[0,1],[1,2],[2,3],[3,0]]);labels=protected_components(4,edges,np.arange(4),np.array([[0,1]]))
    assert labels[0]!=labels[1]
    assert len(np.unique(labels))==2


def test_step_preserved_without_turning_two_flat_sides_into_rough_ground():
    xyz=surface(.8);f=surface_features(xyz,None,checked_settings())
    edge=(np.abs(f['centers'][:,1])<.75)&(f['centers'][:,0]>2)&(f['centers'][:,0]<7)
    assert np.nanmax(f['relief'][edge])<1e-6
    assert len(f['forbidden_pairs'])>10
    a,b=f['forbidden_pairs'].T;assert np.all(f['regions'][a]!=f['regions'][b])


def test_intensity_boundary_changes_spatial_regions_even_on_identical_geometry():
    xyz=surface();strength=np.where(xyz[:,1]<0,40.,160.)
    f=surface_features(xyz,strength,checked_settings());flat=surface_features(xyz,np.full(len(xyz),90.),checked_settings())
    assert len(np.unique(flat['regions']))==1
    assert len(np.unique(f['regions']))==2 and f['boundary_report']['detected_intensity_pairs']>10
    assert np.isfinite(f['relief']).all()


def test_smooth_sloped_surface_is_not_cut_as_height_steps():
    xyz=surface();xyz[:,2]=.35*xyz[:,1]+.10*xyz[:,0]
    f=surface_features(xyz,None,checked_settings())
    assert len(f['forbidden_pairs'])==0
    assert len(np.unique(f['regions']))==1


def test_region_evidence_cannot_vote_across_boundary():
    raw=np.array([0,UNKNOWN,2,UNKNOWN],dtype=np.uint16);scores=np.array([.8,0,.8,0])
    f=dict(regions=np.array([1,1,2,2]),counts=np.full(4,20),rule_conflict=raw==UNKNOWN,ground=np.zeros(4))
    labels,_,resolved=regional_evidence(f,raw,scores,checked_settings())
    np.testing.assert_array_equal(labels,[0,0,2,2]);assert resolved.sum()==2
    f['ground'][3]=np.nan;labels,_,_=regional_evidence(f,raw,scores,checked_settings());assert labels[3]==UNKNOWN


def test_observed_boundary_is_not_overwritten_by_temporal_history():
    t=TemporalClasses(checked_settings());a=features();a['boundary_cells']=np.zeros(180,dtype=bool)
    t.update(a,np.zeros(180,dtype=np.uint16),np.full(180,.8),10**9)
    b=features(.15);b['boundary_cells']=np.ones(180,dtype=bool)
    labels,_,report=t.update(b,np.full(180,2,dtype=np.uint16),np.full(180,.8),1500000000)
    assert np.all(labels==2) and report['temporal_held_cells']==0


def test_boundary_display_transforms_once_and_preserves_header():
    from std_msgs.msg import Header
    from autohar_semantic_regions.io import boundary_message,decode_cloud
    from pkg_harvester_localization.harvest_map import mount_rotation
    xyz=surface(.8);f=surface_features(xyz,None,checked_settings());g=dict(mount_pitch_deg=27.)
    h=Header();h.frame_id='lidar_link';h.stamp.sec=12
    msg=boundary_message(f,g,h,.25);ref=decode_cloud(msg)@mount_rotation(g).T
    assert msg.header==h and msg.width==5*len(f['forbidden_pairs'])
    # The true synthetic interface is Y=0; its displayed face traces stay there.
    np.testing.assert_allclose(ref[:,1],0.,atol=1e-6)
    assert np.isfinite(ref).all()
