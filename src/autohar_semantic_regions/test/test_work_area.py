import numpy as np
from autohar_semantic_regions.core import geometry_regions,UNKNOWN
from autohar_semantic_regions.work_area import WorkAreaPipeline,checked_settings,PALETTE
from autohar_semantic_regions.temporal import TemporalClasses,align_frames


def config():
    return dict(range_m=[0.,50.],mount_pitch_deg=0.,self_filter=dict(enabled=False,boxes=[]))


def scene():
    rng=np.random.default_rng(44)
    x,y=np.meshgrid(np.arange(1,12,.09),np.arange(-6,6,.09));x=x.ravel();y=y.ravel()
    z=np.full(len(x),-2.5)+rng.normal(0,.003,len(x))
    harvested=(y>-1.5)&(y<1.5)&(x<8);z[harvested]+=rng.uniform(0,.22,harvested.sum())
    crop=(y>3)&(y<5)&(x<8);z[crop]+=.75+rng.uniform(0,.40,crop.sum())
    roof=(y>-5)&(y<-2)&(x>9);z[roof]+=.95
    return np.column_stack([x,y,z])


def test_ground_relative_classes_separate_flat_roof_from_road_and_keep_all_points():
    xyz=scene();r=geometry_regions(xyz,config());w=WorkAreaPipeline().process(r,config(),10**9,np.full(len(xyz),90.))
    cases=[(1,(xyz[:,0]>2)&(xyz[:,0]<7)&(xyz[:,1]>-5)&(xyz[:,1]<-3)),
           (2,(xyz[:,0]>2)&(xyz[:,0]<7)&(xyz[:,1]>-.8)&(xyz[:,1]<.8)),
           (0,(xyz[:,0]>2)&(xyz[:,0]<7)&(xyz[:,1]>3.6)&(xyz[:,1]<4.4)),
           (3,(xyz[:,0]>9.7)&(xyz[:,0]<11.2)&(xyz[:,1]>-4.3)&(xyz[:,1]<-2.7))]
    for label,mask in cases:
        assert np.mean(w['labels'][mask]==label)>.65,(label,np.unique(w['labels'][mask],return_counts=True))
    np.testing.assert_array_equal(r['xyz'],xyz)
    assert len(w['labels'])==len(xyz) and set(w['labels'])<=set([0,1,2,3,UNKNOWN])
    assert len(np.unique(PALETTE,axis=0))==4
    np.testing.assert_array_equal(w['raw_scores'],w['scores'])


def test_rigid_pitch_is_applied_once_and_input_points_stay_original():
    from pkg_harvester_localization.harvest_map import mount_rotation
    upright=scene();g=config();g['mount_pitch_deg']=27.
    source=upright@mount_rotation(g);r=geometry_regions(source,g)
    w=WorkAreaPipeline().process(r,g,10**9)
    reference=WorkAreaPipeline().process(geometry_regions(upright,config()),config(),10**9)
    np.testing.assert_array_equal(w['labels'],reference['labels'])
    np.testing.assert_array_equal(r['xyz'],source)


def test_empty_and_insufficient_ground_support_remain_unknown():
    for xyz in [np.empty((0,3)),np.array([[1.,1.,0.],[1.1,1.1,.2]])]:
        r=geometry_regions(xyz,config());w=WorkAreaPipeline().process(r,config(),1)
        assert np.all(w['labels']==UNKNOWN)


def features(translation=0.):
    rng=np.random.default_rng(22);centers=rng.uniform([-4,-3,-1],[4,3,1],(180,3))+np.array([translation,0,0])
    return dict(centers=centers,height=np.tile([.1,.2,.4],(180,1)),relief=np.full(180,.10),intensity=np.tile([80,90,100],(180,1)))


def test_alignment_recovers_small_motion_and_rejects_nonoverlap():
    a=features()['centers'];b=a+np.array([.15,-.05,.02]);transform,report=align_frames(a,b,.5)
    assert report['alignment_accepted'];np.testing.assert_allclose(transform[1],[.15,-.05,.02],atol=.01)
    transform,report=align_frames(a,b+20,.5);assert transform is None


def test_temporal_holds_one_frame_flicker_but_accepts_persistent_change():
    t=TemporalClasses(checked_settings());a=np.zeros(180,dtype=np.uint16);b=np.full(180,2,dtype=np.uint16);score=np.full(180,.8)
    t.update(features(),a,score,10**9)
    held,_,info=t.update(features(.15),b,score,1500000000)
    assert np.mean(held==0)>.95 and info['temporal_held_cells']>170
    changed,_,_=t.update(features(.30),b,score,2000000000)
    assert np.mean(changed==2)>.95


def test_new_other_unknowns_and_height_changes_are_not_hidden_by_history():
    a=np.zeros(180,dtype=np.uint16);score=np.full(180,.8)
    for new in [3,UNKNOWN]:
        t=TemporalClasses(checked_settings());t.update(features(),a,score,10**9)
        labels,_,_=t.update(features(.1),np.full(180,new,dtype=np.uint16),score,1500000000)
        assert np.all(labels==new)
    t=TemporalClasses(checked_settings());t.update(features(),a,score,10**9)
    f=features(.1);f['height']-=.5
    labels,_,info=t.update(f,np.full(180,2,dtype=np.uint16),score,1500000000)
    assert np.all(labels==2) and info['temporal_associated_cells']==0


def test_time_reversal_gap_and_bad_alignment_reset_history():
    a=np.zeros(180,dtype=np.uint16);b=np.full(180,2,dtype=np.uint16);score=np.full(180,.8)
    for stamp,shift in [(10**9,0.),(3*10**9,0.),(1500000000,20.)]:
        t=TemporalClasses(checked_settings());t.update(features(),a,score,10**9)
        labels,_,info=t.update(features(shift),b,score,stamp)
        assert np.all(labels==2) and info['temporal_associated_cells']==0
