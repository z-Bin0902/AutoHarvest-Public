from bindings import *
import unittest,copy,time
import numpy as np
from test_v3 import Rules
from native_map import NativeMap
from semantic_v3 import SemanticMap,UpdateConfig
from pkg_harvester_localization.harvest_map import HarvestMap

class Native(unittest.TestCase):
    def setUp(self):
        self.cfg=read(ROOT/'config/run.json');self.cfg.update(model_id='synthetic',session='s',start_ns=0)
        self.cfg['navigation'].update(frame_id='enu',geodetic_origin=[0,0,0])
        self.native=NativeMap(self.cfg);self.geometry=HarvestMap(self.cfg['navigation'])
        self.reference=SemanticMap(UpdateConfig(),model_id='synthetic',frame_id='enu',origin=[0,0,0],session='s')
        self.planar=SemanticMap(UpdateConfig(),model_id='synthetic',frame_id='enu',origin=[0,0,0],session='s',planar=True)
        self.obs=Rules().obs
    def tearDown(self):self.native.close()
    def apply(self,obs,extra=None):
        visible=np.column_stack([obs.xyz,np.zeros(len(obs.xyz))]).astype(np.float32)
        geom=visible if extra is None else np.concatenate([extra,visible]);origins=np.zeros((len(geom),3))
        out,reason=self.native.observe(obs,geom,origins,np.full((len(visible),3),128,np.uint8));self.assertIsNone(reason)
        before=set(self.geometry.current);self.geometry.observe(geom,origins,obs.timestamp_ns/1e9)
        removed=before-set(self.geometry.current);self.reference.clear(removed,obs.timestamp_ns)
        self.reference.observe(obs);xy=self.planar.observe(obs)
        for k in removed:
            planar=(k[0],k[1],0);r=self.planar.records.get(planar)
            if planar not in xy['updates'] and r and tuple(np.floor(np.array(r['latest_point'])/.25).astype(int))==k:self.planar.clear([planar],obs.timestamp_ns)
        a=self.native.export();g=a[a['layer']==0]
        self.assertEqual({tuple(x) for x in np.column_stack([g[k][g['active']==1] for k in ['kx','ky','kz']])},set(self.geometry.current))
        for row in g:
            k=tuple(int(row[x]) for x in ['kx','ky','kz'])
            if k in self.geometry.current:np.testing.assert_allclose(row['point'],self.geometry.current[k][0],atol=2e-6)
        for layer,core in [(0,self.reference),(1,self.planar)]:
            for row in a[a['layer']==layer]:
                k=tuple(int(row[x]) for x in ['kx','ky','kz']);r=core.records.get(k)
                if r is None:continue
                np.testing.assert_allclose(row['probability'],r['probability'],atol=1e-12)
                self.assertEqual(row['count'],r['total']);self.assertEqual(row['stable'],r['stable_semantic'])
                if not (row['active'] and not r['active']):self.assertEqual(row['semantic'],r['semantic'])
        return out,a
    def test_repeated_weak_changed_and_gaps(self):
        for t,p in [(1,None),(1.1,[.01,.01,.97,.01]),(1.2,[.26,.24,.26,.24]),(1.4,[.01,.01,.97,.01]),(1.6,[.01,.01,.97,.01]),(12,[.01,.97,.01,.01])]:
            o=self.obs(t,p,xyz=[[2.1,.1,1.1]]*10);self.apply(o)
        _,reason=self.native.observe(o,np.zeros((1,4)),np.zeros((1,3)),np.zeros((10,3),np.uint8))
        self.assertEqual(reason,'duplicate_packet')
        o=self.obs(13,xyz=[[2.1,.1,.1]],chain=1);self.apply(o)
    def test_random_geometry_and_semantics(self):
        rng=np.random.default_rng(44)
        for i in range(12):
            xyz=np.column_stack([rng.uniform(3,15,700),rng.uniform(-2,2,700),rng.uniform(-1,1,700)])
            o=self.obs(i+1,xyz=xyz.tolist());o.probability=rng.dirichlet([.3,.3,.3,.3],len(xyz));o.pixels=rng.integers(0,1000,(len(xyz),2))
            self.apply(o)
    def test_clear_and_geometry_only_reoccupation(self):
        self.apply(self.obs(1,xyz=[[2.1,.1,.1]]))
        for t in [2,3,4]:self.apply(self.obs(t,xyz=[[5.1,.1,.1]]))
        _,a=self.apply(self.obs(5,xyz=[[5.1,.1,.1]]),np.array([[2.1,.1,.1,0]],np.float32))
        r=a[(a['layer']==0)&(a['kx']==8)][0]
        self.assertTrue(r['active']);self.assertEqual(r['semantic'],65535);self.assertEqual(r['stable'],0)
        self.apply(self.obs(6,[.01,.01,.97,.01],xyz=[[2.1,.1,.1]]))

    def test_aggregation_exact_duplicates_order_and_boundaries(self):
        from semantic_core import aggregate_frame
        rng=np.random.default_rng(1117)
        self.assertIsNotNone(self.native.aggregate_native)
        for dtype in (np.float32,np.float64):
            xyz=rng.integers(-4,5,(1200,3)).astype(dtype)*.25
            xyz[:8,0]=np.array([0.,-.25,.25,np.nextafter(dtype(.25),dtype(0)),
                np.nextafter(dtype(.25),dtype(1)),np.nextafter(dtype(-.25),dtype(-1)),1e6,-1e6],dtype)
            pixels=rng.integers(0,3,(1200,2))
            probability=rng.dirichlet([1,2,3,4],1200).astype(dtype)
            for n in (0,1,1200):
                for planar in (False,True):
                    points=xyz[:n].copy()
                    if planar:points[:,2]=0
                    # Slices exercise adapter copies, while preserving the reference's float32 quantization.
                    p=probability[:n,::-1];uv=pixels[:n,::-1]
                    actual=self.native.aggregate_frame(points,p,uv,.25)
                    expected=aggregate_frame(points,p,uv,.25)
                    for left,right in zip(actual,expected):np.testing.assert_array_equal(left,right)
        xyz=np.zeros((3,3));pixels=np.array([[5,1],[5,1],[1,2]])
        probability=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,1.,0]])
        keys,p,count,representative=self.native.aggregate_frame(xyz,probability,pixels,.25)
        np.testing.assert_array_equal(p,[[.5,0,.5,0]])
        np.testing.assert_array_equal(count,[2])
        np.testing.assert_array_equal(representative,[2])  # smallest pixel, not smallest input index

    def test_aggregation_older_library_falls_back(self):
        from semantic_core import aggregate_frame
        function=self.native.aggregate_native
        try:
            self.native.aggregate_native=None
            obs=self.obs(1,xyz=[[2.1,.1,.1]]*10)
            actual=self.native.aggregate_frame(obs.xyz,obs.probability,obs.pixels,.25)
            expected=aggregate_frame(obs.xyz,obs.probability,obs.pixels,.25)
            for left,right in zip(actual,expected):np.testing.assert_array_equal(left,right)
        finally:self.native.aggregate_native=function

    def test_aggregation_keeps_reference_dtype_restrictions(self):
        from semantic_core import aggregate_frame
        obs=self.obs(1,xyz=[[2.1,.1,.1]]*3)
        for dtype in (np.uint64,np.float64):
            pixels=obs.pixels.astype(dtype)
            actual=self.native.aggregate_frame(obs.xyz,obs.probability,pixels,.25)
            expected=aggregate_frame(obs.xyz,obs.probability,pixels,.25)
            for left,right in zip(actual,expected):np.testing.assert_array_equal(left,right)
        wide=obs.probability.astype(np.longdouble)
        if not np.can_cast(wide.dtype,np.float64):
            with self.assertRaises(TypeError):aggregate_frame(obs.xyz,wide,obs.pixels,.25)
            with self.assertRaises(TypeError):self.native.aggregate_frame(obs.xyz,wide,obs.pixels,.25)

if __name__=='__main__':unittest.main(verbosity=2)
