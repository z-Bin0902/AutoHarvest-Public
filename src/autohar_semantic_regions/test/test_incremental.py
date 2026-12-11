import numpy as np
from autohar_semantic_regions.region_math import quantiles
from autohar_semantic_regions.multiscale import MultiscalePartition
from autohar_semantic_regions.work_area import surface_features,checked_settings,WorkAreaPipeline
from autohar_semantic_regions.core import geometry_regions
from autohar_semantic_regions.io import RegionColorCache,region_colors
from test_boundaries import surface
from test_work_area import scene,config


def test_batched_quantiles_match_finite_numpy_with_missing_columns():
    rng=np.random.default_rng(92);x=rng.normal(size=(17,4,5));x[::3,1,2]=np.nan;x[:,3,4]=np.nan
    actual=quantiles(x)
    for i in range(4):
        for j in range(5):
            finite=x[:,i,j][np.isfinite(x[:,i,j])]
            expected=np.quantile(finite,[.1,.5,.9]) if len(finite) else np.full(3,np.nan)
            np.testing.assert_allclose(actual[:,i,j],expected,atol=1e-14,equal_nan=True)
    np.testing.assert_allclose(quantiles(x.transpose(1,0,2),axis=1),actual,equal_nan=True)


def test_existing_region_colors_reused_new_id_only_and_all_points_kept():
    cache=RegionColorCache()
    for ids,new,reused in [(np.array([0,1,1,2,2]),2,0),(np.array([2,1,3,3,0,2]),1,2)]:
        packed=cache.packed(ids);rgb=region_colors(ids)
        np.testing.assert_array_equal(packed,(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2])
        assert len(packed)==len(ids) and cache.new_ids==new and cache.reused_ids==reused


def test_missing_cell_does_not_invalidate_entire_static_scene():
    xyz=surface();c=checked_settings(dict(hierarchy_enabled=1));p=MultiscalePartition()
    surface_features(xyz,np.full(len(xyz),80.),c,partition=p)
    keep=~((xyz[:,0]>3)&(xyz[:,0]<3.25)&(xyz[:,1]>.5)&(xyz[:,1]<.75))
    f=surface_features(xyz[keep],np.full(keep.sum(),80.),c,partition=p)
    assert 0<f['boundary_report']['reused_partition_cells']<len(f['keys'])
    assert len(f['inverse'])==keep.sum() and len(np.unique(f['regions']))==1


def test_updated_patch_rechecked_instead_of_stale_cached_partition():
    xyz=surface();c=checked_settings(dict(hierarchy_enabled=1));p=MultiscalePartition()
    surface_features(xyz,np.full(len(xyz),80.),c,partition=p)
    current=xyz.copy();current[current[:,1]<0,2]+=.8
    f=surface_features(current,np.full(len(xyz),80.),c,partition=p)
    assert f['boundary_report']['recomputed_partition_cells']>0
    assert len(np.unique(f['regions']))==2
    left=np.unique(f['regions'][f['centers'][:,1]<-.5]);right=np.unique(f['regions'][f['centers'][:,1]>.5])
    assert not np.intersect1d(left,right).size


def test_candidate_joint_region_consistency_preserves_known_four_surface_fixture():
    xyz=scene();w=WorkAreaPipeline(dict(hierarchy_enabled=1)).process(geometry_regions(xyz,config()),config(),10**9,np.full(len(xyz),90.))
    cases=[(1,(xyz[:,0]>2)&(xyz[:,0]<7)&(xyz[:,1]>-5)&(xyz[:,1]<-3)),
           (2,(xyz[:,0]>2)&(xyz[:,0]<7)&(abs(xyz[:,1])<.8)),
           (0,(xyz[:,0]>2)&(xyz[:,0]<7)&(xyz[:,1]>3.6)&(xyz[:,1]<4.4)),
           (3,(xyz[:,0]>9.7)&(xyz[:,0]<11.2)&(xyz[:,1]>-4.3)&(xyz[:,1]<-2.7))]
    for label,mask in cases:
        assert np.mean(w['labels'][mask]==label)>.65
