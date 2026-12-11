"""Mechanism tests; the separate recorded agricultural acceptance failure remains open."""
import json
import numpy as np
from autohar_semantic_regions.multiscale import MultiscalePartition
from autohar_semantic_regions.region_memory import RegionMemory,region_classes
from autohar_semantic_regions.work_area import surface_features,checked_settings
from autohar_semantic_regions.core import UNKNOWN
from test_boundaries import surface


def settings():return checked_settings(dict(hierarchy_enabled=1))


def test_unchanged_tiles_reuse_partition_and_changed_tiles_invalidate_contacts():
    xyz=surface();c=settings();partition=MultiscalePartition();strength=np.full(len(xyz),80.)
    first=surface_features(xyz,strength,c,partition=partition)
    second=surface_features(xyz,strength,c,partition=partition)
    assert first['boundary_report']['reused_partition_cells']==0
    assert second['boundary_report']['reused_partition_cells']==len(second['keys'])
    np.testing.assert_array_equal(first['regions'],second['regions'])
    strength[xyz[:,1]<0]=150.
    changed=surface_features(xyz,strength,c,partition=partition)
    assert changed['boundary_report']['recomputed_partition_cells']>0
    assert len(np.unique(changed['regions']))==2
    a,b=changed['forbidden_pairs'].T
    assert np.all(changed['regions'][a]!=changed['regions'][b])


def test_coarse_window_never_joins_disconnected_observed_islands():
    x,y=np.meshgrid(np.arange(.025,1.975,.05),np.arange(.025,1.975,.05))
    xyz=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    xyz=xyz[(xyz[:,0]<.5)|(xyz[:,0]>1.5)]
    f=surface_features(xyz,None,settings())
    assert len(np.unique(f['regions']))==2


def test_region_vote_is_uniform_and_does_not_invent_missing_evidence():
    f=dict(regions=np.repeat([1,2],10),counts=np.full(20,20))
    raw=np.r_[np.zeros(8),[1,1],np.full(10,UNKNOWN)].astype(np.uint16)
    labels,_,e=region_classes(f,raw,np.full(20,.8),settings())
    assert np.all(labels[:10]==0) and np.all(labels[10:]==UNKNOWN)
    assert e[2]['known_evidence_fraction']==0


def fixture(regions):
    n=len(regions);centers=np.column_stack((np.arange(n)*.25+.125,np.zeros(n)+.125,np.zeros(n)))
    return dict(regions=np.array(regions),counts=np.full(n,20),keys=np.column_stack((np.arange(n),np.zeros(n))).astype(int),
        centers=centers,height=np.tile([.2,.3,.5],(n,1)),z=np.tile([0.,.1,.3],(n,1)),
        relief=np.full(n,.1),intensity=np.tile([70.,80.,90.],(n,1)),up=np.ones(n))


def update(memory,regions,stamp=10**9,label=0):
    memory.stamp=stamp;f=fixture(regions);raw=np.full(len(regions),label,dtype=np.uint16)
    evidence={int(r):dict(known_evidence_fraction=1.,purity=1.,class_evidence=[1,0,0,0],hypothesis=label) for r in regions}
    return memory.update(f,raw,np.full(len(regions),.8),evidence)


def test_region_split_ids_unique_merge_lineage_and_json_statistics():
    m=RegionMemory(settings(),MultiscalePartition())
    _,_,first,_,_=update(m,[1,1,1,1])
    _,_,split,stats,report=update(m,[1,1,2,2],1500000000)
    assert len(np.unique(split))==2 and np.count_nonzero(split==first[0])==2
    assert any(e['type']=='split_or_replaced' for e in report['region_events'])
    _,_,merged,stats,report=update(m,[1,1,1,1],2000000000)
    assert len(np.unique(merged))==1
    assert any(e['type']=='merge' for e in report['region_events'])
    assert max(s['observed_frames'] for s in stats)>=2
    json.dumps(stats,allow_nan=False)


def test_alignment_is_current_to_local_and_time_reversal_clears_memory():
    rng=np.random.default_rng(451);a=rng.uniform([-4,-3,-1],[4,3,1],(600,3))
    m=RegionMemory(settings(),MultiscalePartition());initial=m.begin(a,10**9)
    moved=m.begin(a+np.array([.13,-.05,.02]),1500000000)
    assert m.registration['alignment_accepted']
    np.testing.assert_allclose(moved,initial,atol=.025)
    update(m,[1,1,1,1],1500000000);old_id=m.next_id
    m.begin(a,10**9)
    assert not m.cells and not m.tracks and m.next_id==old_id
    assert m.registration['temporal_reset_reason']=='nonmonotonic_or_time_gap'


def test_display_inverts_local_alignment_before_single_mount_rotation():
    from autohar_semantic_regions.io import boundary_message,decode_cloud
    from pkg_harvester_localization.harvest_map import mount_rotation
    from scipy.spatial.transform import Rotation
    from std_msgs.msg import Header
    f=surface_features(surface(.8),None,settings());h=Header();h.frame_id='lidar_link'
    g=dict(mount_pitch_deg=27.)
    base=decode_cloud(boundary_message(f,g,h,.25))@mount_rotation(g).T
    r=Rotation.from_euler('z',.1).as_matrix();t=np.array([.3,-.2,.1])
    f['frame_to_local_rotation']=r;f['frame_to_local_translation']=t
    moved=decode_cloud(boundary_message(f,g,h,.25))@mount_rotation(g).T
    np.testing.assert_allclose(moved@r.T+t,base,atol=1e-6)
