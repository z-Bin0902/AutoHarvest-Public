"""ctypes adapter for the CPU map engine; exact original observation validation."""
from bindings import *
import ctypes as C
from dataclasses import asdict
from collections import OrderedDict
import numpy as np
from semantic_v3 import UpdateConfig
from semantic_core import PersistentSemanticMap,FusionConfig,aggregate_frame
from delta_contract import DTYPE
from dual_fusion import semantic_model_id

SOURCE=np.dtype([(k,'<i8') for k in ['frame','point','time','u','v']])
EXPORT=np.dtype([('kx','<i4'),('ky','<i4'),('kz','<i4'),('layer','u1'),('active','u1'),('semantic','<u2'),('stable','<u2'),('flags','<u2'),
    ('point','<f4',(4,)),('rgb','<u4'),('confidence','<f4'),('probability','<f8',(4,)),('latest_probability','<f8',(4,)),('mass','<f8'),
    ('semantic_point','<f8',(3,)),*[(k,'<i8') for k in ['first','last','valid','stable_time','clear','pending','chain']],
    ('count','<u4'),('switches','<u4'),('first_source',SOURCE),('last_source',SOURCE),('stable_source',SOURCE)])

class Inputs(C.Structure):
    _fields_=[(n,C.c_void_p if p else C.c_int64) for n,p in [
        ('geom',1),('origins',1),('ng',0),('keys',1),('prob',1),('xyz',1),('sources',1),('ns',0),
        ('xykeys',1),('xyprob',1),('xyxyz',1),('xysources',1),('nxy',0),('visible',1),('rgb',1),('nv',0),
        ('stamp',0),('chain',0),('frame',0)]]

class NativeMap:
    def __init__(self,cfg):
        self.cfg=cfg;self.update_config=UpdateConfig(**cfg.get('semantic_update',{}));u=self.update_config;n=cfg['navigation']
        if u.voxel_m!=n['voxel_m']:raise ValueError('Semantic and geometry voxel mismatch')
        self.binding=dict(model_id=semantic_model_id(cfg),frame_id=n['frame_id'],origin=n['geodetic_origin'],session=cfg['session'])
        self.validator=PersistentSemanticMap(FusionConfig(),**self.binding);self.last=-1;self.frames=[];self.packets=OrderedDict()
        self.lib=C.CDLL(str(NATIVE/'libmap_native.so'))
        # Older installed libraries retain the NumPy reference until rebuilt.
        self.aggregate_native=getattr(self.lib,'map_aggregate',None)
        if self.aggregate_native is not None:
            self.aggregate_native.argtypes=[C.c_int64]+[C.c_void_p]*7
            self.aggregate_native.restype=C.c_int64
        self.lib.map_create.argtypes=[C.c_void_p,C.c_int64];self.lib.map_create.restype=C.c_void_p
        self.lib.map_destroy.argtypes=[C.c_void_p]
        self.lib.map_update.argtypes=[C.c_void_p,C.POINTER(Inputs)];self.lib.map_update.restype=C.c_int
        for name in ['map_delta','map_export']:
            f=getattr(self.lib,name);f.argtypes=[C.c_void_p,C.POINTER(C.c_int64)];f.restype=C.c_void_p
        self.lib.map_stats.argtypes=[C.c_void_p,C.c_void_p];self.lib.map_error.argtypes=[C.c_void_p];self.lib.map_error.restype=C.c_char_p
        assert self.lib.map_delta_size()==DTYPE.itemsize
        assert self.lib.map_export_size()==EXPORT.itemsize,(self.lib.map_export_size(),EXPORT.itemsize)
        p=np.array([n['voxel_m'],n['map_cell_m'],n['ray_budget'],n['clear_confirmations'],n['ray_max_range_m'],n['max_voxels'],
            u.confidence_min,u.margin_min,u.max_history_weight,u.observation_half_life_s,u.reobserve_reset_s,u.pending_limit_s,u.minimum_weight],np.float64)
        self.handle=self.lib.map_create(p.ctypes.data,cfg['start_ns'])
        if not self.handle:raise RuntimeError('Native map allocation failed')

    def arrays(self,name,dtype):
        count=C.c_int64();ptr=getattr(self.lib,name)(self.handle,C.byref(count))
        if not count.value:return np.empty(0,dtype=dtype)
        raw=(C.c_ubyte*(count.value*dtype.itemsize)).from_address(ptr)
        return np.frombuffer(raw,dtype=dtype).copy()

    def aggregate_frame(self,xyz,probability,pixels,voxel_m):
        """Preserve reference quantization, ordering, duplicate weight and source indices."""
        if (self.aggregate_native is None or np.asarray(pixels).dtype.kind not in 'iu'
                or np.asarray(pixels).dtype == np.uint64 or not np.can_cast(np.asarray(probability).dtype,np.float64)):
            return aggregate_frame(xyz,probability,pixels,voxel_m)
        keys=np.ascontiguousarray(np.floor(np.asarray(xyz)/voxel_m),dtype=np.int64)
        probability=np.ascontiguousarray(probability,dtype=np.float64)
        pixels=np.ascontiguousarray(pixels,dtype=np.int64);n=len(keys)
        if keys.shape!=(n,3) or probability.shape!=(n,4) or pixels.shape!=(n,2):
            raise ValueError('Aggregation shape')
        out_keys=np.empty((n,3),np.int64);mean=np.empty((n,4),np.float64)
        count=np.empty(n,np.int64);representative=np.empty(n,np.int64)
        size=self.aggregate_native(n,*[x.ctypes.data for x in (keys,pixels,probability,out_keys,mean,count,representative)])
        if size<0:raise RuntimeError('Native aggregation allocation failed')
        return out_keys[:size],mean[:size],count[:size],representative[:size]

    def observe(self,obs,geom,origins,rgb):
        ids=self.validator._validate(obs)
        if np.shape(geom)!=(len(geom),4) or np.shape(origins)!=(len(geom),3):raise ValueError('Geometry/origin shape')
        if np.shape(rgb)!=(len(obs.xyz),3):raise ValueError('Visible RGB shape')
        if obs.packet_id in self.packets:return None,'duplicate_packet'
        if obs.timestamp_ns<=self.last:return None,'duplicate_or_out_of_order'
        if not obs.pose_valid:return None,'missing_pose_support'
        if abs(obs.timestamp_ns-obs.source['lidar_stamp_ns'])>self.update_config.max_pair_delta_s*1e9:return None,'pair_exceeds_limit'
        if not len(ids):return None,'no_valid_observations'
        buffers=[];kwargs={}
        for planar in [False,True]:
            xyz=obs.xyz[ids].copy()
            if planar:xyz[:,2]=0
            keys,p,counts,reps=self.aggregate_frame(xyz,obs.probability[ids],obs.pixels[ids],self.update_config.voxel_m)
            selected=ids[reps];source=np.column_stack([obs.point_index[selected],obs.point_time_ns[selected],obs.pixels[selected],counts])
            prefix='xy' if planar else ''
            for name,data,typ in [('keys',keys,np.int64),('prob',p,np.float64),('xyz',obs.xyz[selected],np.float64),('sources',source,np.int64)]:
                arr=np.ascontiguousarray(data,dtype=typ);buffers.append(arr);kwargs[prefix+name]=arr.ctypes.data
            kwargs['nxy' if planar else 'ns']=len(keys)
        for name,data,typ in [('geom',geom,np.float32),('origins',origins,np.float64),('visible',np.column_stack([obs.xyz,np.zeros(len(obs.xyz))]),np.float32),('rgb',rgb,np.uint8)]:
            arr=np.ascontiguousarray(data,dtype=typ);buffers.append(arr);kwargs[name]=arr.ctypes.data
        if not np.isfinite(geom).all() or not np.isfinite(origins).all() or not np.isfinite(obs.xyz).all():raise ValueError('Nonfinite geometry')
        inp=Inputs(**kwargs,ng=len(geom),nv=len(rgb),stamp=obs.timestamp_ns,chain=obs.pose_chain,frame=len(self.frames))
        if self.lib.map_update(self.handle,C.byref(inp))!=0:raise RuntimeError(self.lib.map_error(self.handle).decode())
        self.frames.append(dict(frame_id=len(self.frames),camera_stamp_ns=obs.timestamp_ns,source=obs.source,
            packet_id=obs.packet_id,pose_chain=obs.pose_chain,model_id=obs.model_id))
        self.last=obs.timestamp_ns;self.packets[obs.packet_id]=None
        while len(self.packets)>512:self.packets.popitem(last=False)
        return self.arrays('map_delta',DTYPE),None

    def stats(self):
        a=np.zeros(9,np.int64);self.lib.map_stats(self.handle,a.ctypes.data)
        return dict(zip(['frames','geometry_records','semantic_records','xy_records','voxel_observations_both_layers',
            'class_switches_both_layers','geometric_clear_events','window_resets_both_layers','reactivations_both_layers'],map(int,a)))

    def export(self):return self.arrays('map_export',EXPORT)

    def friendly(self,rows):
        a=dict(voxel_key=np.column_stack([rows[k] for k in ['kx','ky','kz']]),xyzi=rows['point'],
            rgb=np.column_stack([(rows['rgb']>>s)&255 for s in [16,8,0]]).astype(np.uint8),
            semantic=rows['semantic'],stable_semantic=rows['stable'],confidence=rows['confidence'],probability=rows['probability'].astype(np.float32),
            latest_probability=rows['latest_probability'].astype(np.float32),flags=rows['flags'],active=rows['active'].astype(bool),
            observation_count=rows['count'],first_ns=rows['first'],last_ns=rows['last'],last_valid_ns=rows['valid'],
            harvest_confirmed=np.zeros(len(rows),bool),semantic_point=rows['semantic_point'])
        for name in ['first','last','stable']:
            s=rows[name+'_source'];a[name+'_source_frame']=s['frame']
            for field,k in [('point_index','point'),('point_time_ns','time'),('u','u'),('v','v')]:a[name+'_source_'+field]=s[k]
        frame=rows['last_source']['frame'];valid=frame>=0
        for field in ['camera_stamp_ns','lidar_stamp_ns']:
            out=np.full(len(rows),-1,np.int64);values=np.array([r['source'][field] for r in self.frames],np.int64)
            if len(values):out[valid]=values[frame[valid]]
            a['source_'+field]=out
        a['model_id']=np.array(self.binding['model_id']);a['frame_id']=np.array(self.binding['frame_id']);a['origin']=np.array(self.binding['origin'])
        return a

    def close(self):
        if self.handle:self.lib.map_destroy(self.handle);self.handle=None
