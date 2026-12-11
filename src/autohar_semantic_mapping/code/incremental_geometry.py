"""Original HarvestMap update equations with packed-key aggregation and deltas.

Range/self filtering, point timing and projection remain upstream and unchanged.
Ray endpoints, half-voxel sampling, hit priority and three-scan clear evidence
are identical to HarvestMap.observe. A regression compares both implementations.
"""
import numpy as np
from pkg_harvester_localization.harvest_map import HarvestMap

BIAS=1<<20
MASK=(1<<21)-1
def pack(keys):
    a=np.asarray(keys,dtype=np.int64)+BIAS
    if np.any(a<0) or np.any(a>MASK):raise ValueError('Metric voxel key exceeds packed range')
    return (a[:,0]<<42)|(a[:,1]<<21)|a[:,2]
def unpack(values):
    a=np.asarray(values,dtype=np.int64)
    return np.column_stack([a>>42,(a>>21)&MASK,a&MASK])-BIAS

class IncrementalGeometry(HarvestMap):
    def __init__(self,config):
        super().__init__(config);self.updates=[];self.removals=[];self.packed_current={}

    def observe(self,xyzi,origins,time_s):
        if not np.isfinite(time_s) or time_s<=self.time:raise ValueError('Map time must increase')
        self.time=float(time_s);self.updates=[];self.removals=[]
        xyzi=np.asarray(xyzi,dtype=np.float32);origins=np.asarray(origins,dtype=float)
        if xyzi.shape!=(len(xyzi),4) or origins.shape!=(len(xyzi),3):raise ValueError('Invalid geometry shapes')
        if not np.isfinite(xyzi).all() or not np.isfinite(origins).all():raise ValueError('Nonfinite geometry')
        self.stats['scans']+=1;self.stats['input_points']+=len(xyzi)
        if not len(xyzi):return
        codes,inv=np.unique(pack(np.floor(xyzi[:,:3]/self.resolution).astype(np.int64)),return_inverse=True)
        counts=np.bincount(inv);means=np.column_stack([np.bincount(inv,weights=xyzi[:,i])/counts for i in range(4)]).astype(np.float32)
        key_list=list(map(tuple,unpack(codes).tolist()));hits=set(map(int,codes))
        cells=list(map(tuple,np.floor(means[:,:2]/self.config['map_cell_m']).astype(np.int64).tolist()))
        if len(self.history)+sum(k not in self.history for k in key_list)>self.config['max_voxels']:raise RuntimeError('Map voxel bound')
        ids=np.linspace(0,len(xyzi)-1,min(len(xyzi),self.config['ray_budget']),dtype=int)
        vectors=xyzi[ids,:3]-origins[ids];lengths=np.linalg.norm(vectors,axis=1);step=self.resolution*.5
        stop=np.minimum(lengths-2*self.resolution,self.config['ray_max_range_m'])
        distances=np.arange(step,max(step,float(stop.max())),step)
        if len(distances):
            valid=distances[None,:]<stop[:,None]
            samples=origins[ids,None,:]+vectors[:,None,:]/np.maximum(lengths[:,None,None],1e-12)*distances[None,:,None]
            free=np.unique(pack(np.floor(samples[valid]/self.resolution).astype(np.int64)))
            for code in map(int,free):
                if code not in hits and code in self.packed_current:
                    k=self.packed_current[code];votes=self.clear_votes.get(k,0)+1;self.clear_votes[k]=votes
                    if votes>=self.config['clear_confirmations']:
                        self.cleared[k]=self.time;del self.current[k];del self.clear_votes[k];del self.packed_current[code]
                        self.stats['cleared_voxels']+=1;self.removals.append(k)
        before=self.config.get('baseline_before_s')
        for k,code,value,cell in zip(key_list,map(int,codes),means,cells):
            point=value.copy()
            self.history.setdefault(k,(point,self.time))
            first=self.first_cells.setdefault(cell,self.time)
            if not self.baseline_frozen and (before is None or self.time<=before) and self.time-first<=self.config['baseline_capture_window_s']:
                self.baseline.setdefault(k,(point,self.time))
            self.current[k]=(point,self.time);self.packed_current[code]=k
            self.clear_votes.pop(k,None);self.cleared.pop(k,None)
        self.updates=key_list
