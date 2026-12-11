from array import array
from types import SimpleNamespace
import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField
from autohar_randla.points import decode, append_semantics, UNKNOWN
from autohar_randla.preprocess import voxelize, patch_indices, network_inputs, select_input


def source_cloud(big=False):
    m=PointCloud2();m.height=2;m.width=2;m.point_step=24;m.row_step=52;m.is_bigendian=big
    m.header.frame_id="lidar_link";m.header.stamp.sec=123;m.header.stamp.nanosec=456
    m.fields=[PointField(name=k,offset=i*4,datatype=7,count=1) for i,k in enumerate(["x","y","z","intensity"])]+[PointField(name="timestamp",offset=16,datatype=8,count=1)]
    raw=np.full((2,52),231,dtype=np.uint8)
    order=">" if big else "<"
    dtype=np.dtype({"names":["x","y","z","intensity","timestamp"],"formats":[order+"f4"]*4+[order+"f8"],"offsets":[0,4,8,12,16],"itemsize":24})
    v=np.ndarray((2,2),dtype=dtype,buffer=raw,strides=(52,24))
    for j,k in enumerate(["x","y","z","intensity"]):v[k]=np.arange(4).reshape(2,2)+j*.25
    v["timestamp"]=np.arange(4).reshape(2,2)+123.456
    m.data=array("B",raw.tobytes());return m


@pytest.mark.parametrize("big",[False,True])
def test_source_fields_and_point_order_are_preserved_with_row_padding(big):
    m=source_cloud(big);before=bytes(m.data);labels=np.array([0,18,UNKNOWN,1],dtype=np.uint16)
    scores=np.array([.9,.8,0,.7],dtype=np.float32);status=np.array([1,1,2,1],dtype=np.uint8)
    palette=np.arange(57,dtype=np.uint8).reshape(19,3)
    result=append_semantics(m,labels,scores,status,palette)
    original=np.ndarray((2,2,24),dtype=np.uint8,buffer=m.data,strides=(52,24,1))
    enriched=np.frombuffer(result.data,dtype=np.uint8).reshape(2,2,36)
    np.testing.assert_array_equal(original,enriched[:,:,:24])
    np.testing.assert_array_equal(decode(result),decode(m))
    order=">" if big else "<"
    ids=np.ndarray((4,),dtype=order+"u2",buffer=result.data,offset=24,strides=(36,))
    confidence=np.ndarray((4,),dtype=order+"f4",buffer=result.data,offset=28,strides=(36,))
    rgb=np.ndarray((4,),dtype=order+"u4",buffer=result.data,offset=32,strides=(36,))
    np.testing.assert_array_equal(ids,labels);np.testing.assert_allclose(confidence,scores)
    assert rgb[0]==(0<<16)|(1<<8)|2
    assert rgb[2]==0x5a5a5a
    assert result.header==m.header and (result.height,result.width)==(2,2)
    assert bytes(m.data)==before


def test_bad_array_length_or_reserved_field_is_rejected():
    m=source_cloud();p=np.zeros((19,3),dtype=np.uint8)
    with pytest.raises(ValueError):append_semantics(m,np.zeros(3),np.zeros(4),np.zeros(4),p)
    m.fields.append(PointField(name="rgb",offset=0,datatype=7,count=1))
    with pytest.raises(ValueError):append_semantics(m,np.zeros(4,dtype=np.uint16),np.zeros(4),np.zeros(4),p)


def test_voxel_centroids_recover_source_membership_without_nearest_extrapolation():
    xyz=np.array([[.01,0,0],[.03,0,0],[.11,0,0],[-.01,0,0]])
    centers,inverse=voxelize(xyz,.1)
    np.testing.assert_allclose(centers[inverse][:,0],[.02,.02,.11,-.01],atol=1e-7)
    assert inverse[0]==inverse[1] and inverse[0]!=inverse[2]


def test_bounded_patches_leave_unvisited_voxels_explicit():
    points=np.column_stack([np.arange(10),np.zeros(10),np.zeros(10)]).astype(np.float32)
    covered=np.zeros(10,dtype=bool)
    ids=patch_indices(points,covered,4,np.random.default_rng(0))
    assert set(ids)=={0,1,2,3}
    covered[ids]=True
    assert covered.sum()==4
    assert 4 in patch_indices(points,covered,4,np.random.default_rng(0))


def test_small_cloud_padding_keeps_every_voxel():
    ids=patch_indices(np.zeros((3,3)),np.zeros(3,dtype=bool),8,np.random.default_rng(0))
    assert len(ids)==8 and set(ids)=={0,1,2}


def test_neighbor_hierarchy_uses_real_geometry_and_preserves_source():
    points=np.random.default_rng(2).normal(size=(1024,3)).astype(np.float32);original=points.copy()
    result=network_inputs(points,[4,4,4,4],16)
    assert [len(x) for x in result["coords"]]==[1024,256,64,16]
    assert [len(x) for x in result["sub_idx"]]==[256,64,16,4]
    assert result["neighbor_indices"][0].shape==(1024,16)
    for xyz,ids in zip(result["coords"],result["neighbor_indices"]):
        assert np.all(np.min(np.linalg.norm(xyz[ids]-xyz[:,None],axis=-1),axis=1)<1e-6)
    np.testing.assert_array_equal(points,original)
    np.testing.assert_allclose(result["features"][:,:2].mean(axis=0),0,atol=1e-6)


def test_confirmed_box_uses_existing_transform_without_changing_xyz():
    g={"range_m":[.5,50],"mount_pitch_deg":27.,"self_filter":{"enabled":True,"frame":"lidar_origin_vehicle_flu","boxes":[{"min_m":[0,-1.95,-3],"max_m":[2.2,3.05,-.5]}]}}
    from pkg_harvester_localization.harvest_map import mount_rotation
    vehicle=np.array([[1,0,-1],[5,0,0]],dtype=float)
    xyz=vehicle@mount_rotation(g);original=xyz.copy()
    valid,removed=select_input(xyz,g)
    assert removed.tolist()==[True,False] and valid.tolist()==[False,True]
    np.testing.assert_array_equal(xyz,original)


def test_invalid_and_out_of_range_points_are_not_model_inputs():
    g={"range_m":[.5,50],"mount_pitch_deg":27.,"self_filter":{"enabled":False,"frame":"lidar_origin_vehicle_flu","boxes":[]}}
    valid,removed=select_input(np.array([[np.nan,0,0],[0,0,0],[51,0,0],[1,0,0]]),g)
    assert valid.tolist()==[False,False,False,True] and not removed.any()
