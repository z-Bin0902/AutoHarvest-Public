import numpy as np
from autohar_planning_core.field_grid import FieldGrid
from autohar_planning_core.harvest_grid import HarvestGrid
from autohar_planning_core import planning_core as pc


def test_harvest_snapshot_and_planner_keep_passage_through_regularization():
    grid = FieldGrid()
    grid.use_reg = True
    positions = np.array([[.125, .125], [.375, .125], [.625, .125], [.875, .125]])
    ix, iy, _ = grid.index(*positions.T)
    grid.harvest(positions, 1.)
    grid.reg[iy, ix] = [pc.NEVER, pc.RICE, pc.BLOCKED, pc.ROAD]
    grid.t_obs[iy, ix] = 2.
    grid.t_reg[iy, ix] = 3.
    grid.cls[iy[-1], ix[-1]] = pc.BLOCKED
    expected = [pc.HARVESTED, pc.HARVESTED, pc.BLOCKED, pc.BLOCKED]
    np.testing.assert_array_equal(grid.classes_at(*positions.T), expected)
    keys, published = grid.world_harvest()
    np.testing.assert_array_equal(published[np.argsort(keys[:, 0])], expected)


def test_follow_retains_global_semantics_and_executed_passage(tmp_path):
    grid=FieldGrid()
    dtype=[('kx','i4'),('ky','i4'),('z','f4'),('layer','u1'),('semantic','u2'),
           ('active','u1'),('confidence','f4'),('observed_s','f4'),('flags','u2')]
    rows=np.zeros(3,dtype=dtype)
    rows['kx']=[-608,0,608]
    rows['layer']=rows['active']=rows['confidence']=1
    rows['semantic']=pc.RICE
    rows['observed_s']=[3.,4.,5.]
    assert grid.apply_delta(rows,5.)==3 and grid.outside==0
    initial_shape=grid.shape
    for x in [152.,-152.,152.,0.]:
        grid.follow((x,0.,0.))
        assert grid.shape==initial_shape
        assert grid.classes_at(np.array([x]),np.array([0.]))[0] in (pc.RICE,pc.HARVESTED)
        grid.harvest(np.array([[x,0.]]),6.)
    grid.follow((152.,0.,0.))
    assert grid.local_observation((152.,0.,0.))==5.
    assert grid.local_observation((152.,48.,0.)) is None
    assert grid.overview().crop_seen.sum()==3
    keys,classes=grid.world_harvest()
    assert set(keys[:,0])=={-608,0,608} and all(classes==pc.HARVESTED)
    path=tmp_path/'history.npz'
    np.savez_compressed(path,**grid.snapshot('field'))
    restored=FieldGrid()
    with np.load(path,allow_pickle=False) as data:restored.restore(data,'field')
    restored.follow((-152.,0.,0.))
    assert restored.overview().harvested.sum()==3
    assert restored.local_observation((-152.,0.,0.)) is None
    old=HarvestGrid((-2,-2,2,2));old.harvest(np.array([[0.,0.]]),1.)
    restored=FieldGrid();restored.restore(old.snapshot('field'),'field')
    assert restored.world_harvest()[0].tolist()==[[0,0]]


def delta(cells,semantics,t):
    dtype=[('kx','i4'),('ky','i4'),('z','f4'),('layer','u1'),('semantic','u2'),
           ('active','u1'),('confidence','f4'),('observed_s','f4'),('flags','u2')]
    rows=np.zeros(len(cells),dtype=dtype)
    rows['kx'],rows['ky']=np.asarray(cells).T
    rows['layer']=rows['active']=rows['confidence']=1
    rows['semantic']=semantics
    rows['observed_s']=t
    return rows


def test_harvested_label_on_ground_the_vehicle_has_not_cut_is_stored_as_assumed_crop(tmp_path):
    # operator rule 2026-11-10 (planning.map.visual_harvested 'crop'): in the field the camera labelled standing rice
    # harvested. Only ground the vehicle has cut is harvested; the label elsewhere is crop on weaker evidence.
    cells=[(0,0),(1,0),(2,0),(3,0)]
    x,y=np.array([.125,.375,.625,.875]),np.full(4,.125)
    labels=[pc.HARVESTED,pc.RICE,pc.BLOCKED,pc.HARVESTED]
    grid=HarvestGrid((-2,-2,2,2));grid.unswept_harvested_is_crop=True
    pick=lambda layer:layer[-grid.k0[1],np.arange(4)-grid.k0[0]]
    grid.harvest(np.array([[.875,.125]]),1.)                       # the vehicle cut the last cell
    grid.apply_delta(delta(cells,labels,2.),2.);grid.remember_crop()
    np.testing.assert_array_equal(pick(grid.cls),[pc.RICE,pc.RICE,pc.BLOCKED,pc.HARVESTED])
    np.testing.assert_array_equal(grid.classes_at(x,y),[pc.RICE,pc.RICE,pc.BLOCKED,pc.HARVESTED])
    np.testing.assert_array_equal(pick(grid.crop_assumed),[True,False,False,False])
    np.testing.assert_array_equal(pick(grid.crop_seen),[False,True,False,False])
    # a rice label where crop was assumed is seen crop; a harvested label where rice was seen takes nothing back
    grid.apply_delta(delta(cells[:2],[pc.RICE,pc.HARVESTED],3.),3.);grid.remember_crop()
    np.testing.assert_array_equal(pick(grid.cls)[:2],[pc.RICE,pc.RICE])
    np.testing.assert_array_equal(pick(grid.crop_assumed)[:2],[False,True])
    np.testing.assert_array_equal(pick(grid.crop_seen)[:2],[True,True])
    # once the vehicle has cut the ground the label is believed
    grid.harvest(np.array([[.125,.125]]),4.)
    grid.apply_delta(delta(cells[:1],[pc.HARVESTED],5.),5.)
    assert pick(grid.cls)[0]==pc.HARVESTED
    # 'label' (default of the grid): the camera's word as it is
    plain=HarvestGrid((-2,-2,2,2))
    plain.apply_delta(delta(cells,labels,2.),2.);plain.remember_crop()
    np.testing.assert_array_equal(pick(plain.cls),labels)
    assert not plain.crop_assumed.any()
    # tiles outside the moving window, the whole-field overview and a job checkpoint keep the assumed crop
    field=FieldGrid();field.unswept_harvested_is_crop=True
    field.apply_delta(delta([(-608,0),(0,0),(608,0)],[pc.HARVESTED]*3,6.),6.)
    overview=field.overview()
    assert overview.crop_assumed.sum()==3 and not overview.crop_seen.any()
    assert all(overview.cls[overview.crop_assumed]==pc.RICE)
    path=tmp_path/'history.npz'
    np.savez_compressed(path,**field.snapshot('field'))
    restored=FieldGrid()
    with np.load(path,allow_pickle=False) as data:restored.restore(data,'field')
    restored.remember_crop()
    assert restored.overview().crop_assumed.sum()==3 and not restored.overview().crop_seen.any()
