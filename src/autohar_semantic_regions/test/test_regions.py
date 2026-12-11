from array import array
from copy import deepcopy
import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2,PointField,Image
from autohar_semantic_regions.core import geometry_regions,associate,local_columns,UNKNOWN
from autohar_semantic_regions.io import enrich,decode_map
from autohar_semantic_regions.pairing import PairCache


def geometry(pitch=0,enabled=False):
    return dict(range_m=[0.0,50.0],mount_pitch_deg=pitch,self_filter=dict(enabled=enabled,boxes=[dict(min_m=[0,-2,-3],max_m=[2,3,-.5])]))


def patch(x=.02,z=.02):
    a,b=np.meshgrid(np.linspace(.02,.20,6),np.linspace(.02,.20,6))
    return np.column_stack((a.ravel()+x,b.ravel(),np.full(a.size,z)))


def projection():
    return dict(expected_image_height=64,expected_image_width=64,r_camera_lidar=np.eye(3).reshape(-1).tolist(),
        t_camera_lidar_m=[0,0,0],fx=100.,fy=100.,cx=32.,cy=32.,min_camera_depth_m=.1,max_camera_depth_m=50.)


def test_neighbor_contact_and_separation():
    xyz=np.vstack([patch(2),patch(2.25),patch(3)])
    g=geometry_regions(xyz,geometry())
    ids=g['point_regions'];assert ids[0]==ids[36] and ids[0]!=ids[72]
    assert np.array_equal(xyz,g['xyz'])


def test_sharp_normal_boundary_stops_merge():
    first=patch(2)
    second=patch(0);second=np.column_stack((np.full(36,2.30),second[:,1],second[:,0]))
    g=geometry_regions(np.vstack([first,second]),geometry())
    assert g['point_regions'][0]!=g['point_regions'][-1]


def test_translation_preserves_shape_descriptors_and_connections():
    a=geometry_regions(np.vstack([patch(2),patch(2.25)]),geometry())
    b=geometry_regions(a['xyz']+np.array([1.,1.,1.]),geometry())
    assert np.allclose(a['roughness'],b['roughness'],atol=1e-9)
    assert np.array_equal(a['point_regions'],b['point_regions'])


def test_vertical_layers_are_separate_but_column_keeps_both():
    g=geometry_regions(np.vstack([patch(2,z=0),patch(2,z=1)]),geometry())
    assert g['point_regions'][0]!=g['point_regions'][-1]
    c=local_columns(g,geometry(),.25)
    assert len(c['xyz'])==1 and c['ref_z_max'][0]-c['ref_z_min'][0]==1


def test_known_mount_filter_does_not_rotate_output():
    from pkg_harvester_localization.harvest_map import mount_rotation
    config=geometry(27,True);upright=np.array([[1,0,-1],[-1,0,-1],[np.nan,0,0]])
    source=upright@mount_rotation(config)
    g=geometry_regions(source,config)
    assert g['status'].tolist()==[2,1,0]
    assert np.allclose(g['xyz'],source,equal_nan=True)


def test_camera_support_and_occluded_points_do_not_inherit_label():
    visible=patch(0,z=5);hidden=visible.copy();hidden[:,2]=5.2
    g=geometry_regions(np.vstack([visible,hidden]),geometry())
    ids,_,_,_,report=associate(g,np.full((64,64),2,dtype=np.uint16),np.full((64,64),.9),projection(),3,
        dict(occlusion_tolerance_m=.05,boundary_margin_px=0))
    assert np.all(ids[:36]==2) and np.all(ids[36:]==UNKNOWN)
    assert report['labeled_points']==36


def test_conflicting_semantics_split_a_continuous_geometric_region():
    xyz=np.vstack([patch(0,z=5),patch(.25,z=5)])
    g=geometry_regions(xyz,geometry());assert len(np.unique(g['point_regions']))==1
    image=np.ones((64,64),dtype=np.uint16);image[:,37:]=2
    ids,_,_,regions,_=associate(g,image,np.full((64,64),.9),projection(),3,dict(boundary_margin_px=0))
    assert np.all(ids[:36]==1) and np.all(ids[36:]==2)
    assert regions[0]!=regions[-1]


def test_unknown_and_low_confidence_are_not_filled_from_geometry():
    g=geometry_regions(patch(0,z=5),geometry())
    for labels,scores in [(np.full((64,64),UNKNOWN,dtype=np.uint16),np.ones((64,64))),
                          (np.zeros((64,64),dtype=np.uint16),np.full((64,64),.1))]:
        ids,_,_,_,_=associate(g,labels,scores,projection(),3)
        assert np.all(ids==UNKNOWN)


def test_point_and_camera_limits_reject_invalid_inputs():
    with pytest.raises(ValueError):geometry_regions(np.zeros((3,2)),geometry())
    with pytest.raises(ValueError):geometry_regions(np.zeros((3,3)),geometry(),dict(max_points=2))
    g=geometry_regions(patch(0,z=5),geometry())
    with pytest.raises(ValueError):associate(g,np.zeros((2,2),dtype=np.uint16),np.ones((2,2)),projection(),3)
    with pytest.raises(ValueError):associate(g,np.full((64,64),4,dtype=np.uint16),np.ones((64,64)),projection(),3)


def cloud(ns=1000000000):
    m=PointCloud2();m.header.frame_id='lidar_link';m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9
    m.height=2;m.width=3;m.point_step=16;m.row_step=56;m.data=array('B',bytes(range(112)))
    m.fields=[PointField(name=k,offset=i*4,datatype=7,count=1) for i,k in enumerate(['x','y','z','intensity'])]
    return m


@pytest.mark.parametrize('big',[False,True])
def test_enrichment_preserves_point_bytes_header_padding_and_endian(big):
    m=cloud();m.is_bigendian=big;original=bytes(m.data)
    out=enrich(m,np.arange(6,dtype=np.uint32),np.array([0,1,UNKNOWN,0,1,UNKNOWN]),
        np.full(6,.8),np.array([3,3,1,3,3,1]),[[255,0,0],[0,255,0]])
    assert out.header==m.header and out.width==3 and out.height==2 and bytes(m.data)==original
    for row in range(2):
        for col in range(3):
            a=row*m.row_step+col*16;b=row*out.row_step+col*out.point_step
            assert bytes(out.data[b:b+16])==original[a:a+16]
    dtype=np.dtype(('>' if big else '<')+'u2')
    assert np.frombuffer(out.data,dtype=dtype,count=1,offset=20)[0]==0
    with pytest.raises(ValueError):enrich(out,np.arange(6))


def image(ns,encoding='16UC1'):
    m=Image();m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9;m.header.frame_id='camera_optical_link'
    m.encoding=encoding;m.width=2;m.height=2;m.step=8;m.data=array('B',bytes(16));return m


def test_pairing_waits_for_future_cloud_and_exact_semantic_identity():
    cache=PairCache(max_clouds=2);cache.add_cloud(cloud(1000000000))
    cache.add_map('labels',image(1040000000),0);cache.add_map('confidence',image(1040000001),0)
    assert cache.ready(.1) is None
    cache.add_map('confidence',image(1040000000),0);assert cache.ready(.1) is None
    cache.add_cloud(cloud(1050000000));job=cache.ready(.2)
    assert job is not None and job[3]==10000000
    assert cache.ready(.3) is None
    cache.add_cloud(cloud(1100000000));assert len(cache.clouds)==2 and cache.evicted_clouds==1


def test_image_endianness_and_row_padding():
    m=image(1);m.is_bigendian=True;m.data=array('B',np.array([[1,2,99,99],[3,4,99,99]],dtype='>u2').tobytes())
    assert decode_map(m,'16UC1').tolist()==[[1,2],[3,4]]


def test_continuous_surface_has_bounded_connected_computational_regions():
    g=geometry_regions(np.vstack([patch(2+i*.25) for i in range(16)]),geometry(),dict(region_span_m=1.0))
    assert len(np.unique(g['point_regions']))>1
    for group in np.unique(g['cell_regions']):
        centers=g['centers_reference'][g['cell_regions']==group]
        assert np.all(np.ptp(centers,axis=0)<=1.0+1e-9)


def test_default_continuous_surface_is_not_split_at_two_meters():
    # A four-meter connected field is one region; a separate patch of the same shape is not joined.
    continuous=np.vstack([patch(2+i*.25) for i in range(16)])
    xyz=np.vstack([continuous,patch(8)])
    g=geometry_regions(xyz,geometry())
    ids=g['point_regions']
    assert np.ptp(g['centers_reference'][:-1,0])>2
    assert len(np.unique(ids[:len(continuous)]))==1
    assert ids[0]!=ids[-1]
    assert np.array_equal(xyz,g['xyz'])


def test_region_span_zero_is_valid_but_negative_and_subvoxel_limits_are_not():
    from autohar_semantic_regions.core import checked_config
    assert checked_config()['region_span_m']==0.0
    for span in [-1.0,.1]:
        with pytest.raises(ValueError):checked_config(dict(region_span_m=span))


def test_intensity_jump_splits_touching_equal_geometry_despite_single_outlier():
    xyz=np.vstack([patch(2),patch(2.25)])
    intensity=np.r_[np.full(36,40.),np.full(36,140.)];intensity[0]=255.
    baseline=geometry_regions(xyz,geometry(),dict(intensity_jump=0),intensity)
    result=geometry_regions(xyz,geometry(),intensity=intensity)
    assert baseline['point_regions'][0]==baseline['point_regions'][-1]
    assert result['point_regions'][0]!=result['point_regions'][-1]
    assert result['report']['intensity_boundary_edges']==1


def test_overlapping_intensity_distributions_and_smooth_long_surface_stay_connected():
    xyz=np.vstack([patch(2),patch(2.25)])
    intensity=np.r_[np.tile([0,40,100],12),np.tile([30,70,130],12)]
    g=geometry_regions(xyz,geometry(),intensity=intensity)
    assert len(np.unique(g['point_regions']))==1
    xyz=np.vstack([patch(2+i*.25) for i in range(16)])
    g=geometry_regions(xyz,geometry(),intensity=np.repeat(np.linspace(40,100,16),36))
    assert len(np.unique(g['point_regions']))==1


def test_height_step_blocks_a_vertical_bridge_between_neighboring_columns():
    # Dense low patch, a vertical bridge, and a high patch on the next XY column.
    low=np.vstack([patch(2) for _ in range(4)])
    bridge=np.vstack([patch(2,z=z) for z in [.22,.32,.52]])
    high=patch(2.25,z=.52);xyz=np.vstack([low,bridge,high])
    # Isolate the height rule: the mixed-height bridge also changes the old scatter descriptor.
    base=geometry_regions(xyz,geometry(),dict(height_jump_m=0,roughness_difference=1.0))
    new=geometry_regions(xyz,geometry(),dict(roughness_difference=1.0))
    assert base['point_regions'][0]==base['point_regions'][-1]
    assert new['point_regions'][0]!=new['point_regions'][-1]
    assert new['report']['height_boundary_edges']>0


def test_missing_or_invalid_intensity_does_not_create_artificial_boundaries():
    xyz=np.vstack([patch(2),patch(2.25)])
    missing=geometry_regions(xyz,geometry())
    invalid=geometry_regions(xyz,geometry(),intensity=np.full(len(xyz),np.nan))
    assert not missing['report']['intensity_available']
    assert invalid['report']['intensity_valid_points']==0
    assert np.array_equal(missing['point_regions'],invalid['point_regions'])
    with pytest.raises(ValueError):geometry_regions(xyz,geometry(),intensity=np.zeros(2))


def test_grouped_quartiles_match_numpy_with_missing_values_and_empty_groups():
    from autohar_semantic_regions.core import grouped_quartiles
    values=np.array([8.,3.,9.,np.nan,1.,2.,10.]);groups=np.array([1,0,1,1,0,0,1])
    q,n=grouped_quartiles(values,groups,3)
    assert n.tolist()==[3,3,0]
    for g in [0,1]:np.testing.assert_allclose(q[g],np.nanquantile(values[groups==g],[.25,.5,.75]))
    assert np.isnan(q[2]).all()


@pytest.mark.parametrize('big',[False,True])
def test_intensity_decoder_preserves_endian_and_row_padding(big):
    from autohar_semantic_regions.io import decode_intensity
    m=cloud();m.is_bigendian=big;raw=bytearray(m.data)
    expected=np.array([0.,5.,70.,110.,200.,255.])
    v=np.ndarray((2,3),dtype=('>' if big else '<')+'f4',buffer=raw,offset=12,strides=(56,16));v[:]=expected.reshape(2,3)
    m.data=array('B',raw);np.testing.assert_array_equal(decode_intensity(m),expected)
    m.fields=m.fields[:3];assert decode_intensity(m) is None
