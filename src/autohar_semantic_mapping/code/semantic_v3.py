"""Bounded per-image evidence, persistent history, explicit current geometry.

No camera/LiDAR projection or motion compensation is implemented here. Inputs
use the original Observation contract and one vote per voxel per source image.
Outside valid observation support, probability and geometry remain unchanged.
"""
from dataclasses import dataclass, asdict
from collections import OrderedDict
import json
import numpy as np
from semantic_core import Observation, aggregate_frame, UNKNOWN

UNKNOWN_FLAG, UNCERTAIN, CONFLICT, PENDING, AGED, CLEARED = 1, 2, 4, 8, 16, 64

@dataclass(frozen=True)
class UpdateConfig:
    voxel_m: float = .25
    confidence_min: float = .5
    margin_min: float = .10
    max_history_weight: float = 2.
    observation_half_life_s: float = 1.
    reobserve_reset_s: float = 5.
    pending_limit_s: float = .75
    minimum_weight: float = .05
    age_notice_s: float = 30.
    max_pair_delta_s: float = .06

class SemanticMap:
    def __init__(self, config, *, model_id, frame_id, origin, session, planar=False):
        self.config=config;self.binding=dict(model_id=model_id,frame_id=frame_id,origin=list(origin),session=session)
        self.planar=planar;self.records={};self.last_timestamp_ns=-1
        self.packets=OrderedDict();self.stats=dict(accepted=0,rejected=0,duplicate=0,voxel_observations=0,
                                                  switches=0,cleared=0,reactivated=0,resets=0)

    def observe(self, obs):
        from semantic_core import PersistentSemanticMap, FusionConfig
        # Reuse the original complete array/coordinate/model validation contract.
        validator=PersistentSemanticMap(FusionConfig(),**self.binding)
        ids=validator._validate(obs)
        if obs.packet_id in self.packets:
            self.stats['duplicate']+=1;return dict(accepted=False,reason='duplicate_packet',updates=[],changes=[])
        if obs.timestamp_ns<self.last_timestamp_ns:
            self.stats['rejected']+=1;return dict(accepted=False,reason='out_of_order',updates=[],changes=[])
        if not obs.pose_valid or abs(obs.timestamp_ns-int(obs.source['lidar_stamp_ns']))>self.config.max_pair_delta_s*1e9:
            self.stats['rejected']+=1;return dict(accepted=False,reason='invalid_pose_or_pair',updates=[],changes=[])
        if not len(ids):
            self.stats['rejected']+=1;return dict(accepted=False,reason='no_valid_observations',updates=[],changes=[])
        xyz=np.asarray(obs.xyz[ids]).copy()
        if self.planar:xyz[:,2]=0.
        keys,probabilities,counts,reps=aggregate_frame(xyz,obs.probability[ids],obs.pixels[ids],self.config.voxel_m)
        self.packets[obs.packet_id]=None
        while len(self.packets)>512:self.packets.popitem(last=False)
        self.last_timestamp_ns=int(obs.timestamp_ns);changed=[];updates=[];cfg=self.config;t=int(obs.timestamp_ns)
        for key,p,n,rep in zip(map(tuple,keys),probabilities,counts,reps):
            r=self.records.get(key)
            if r is not None and r['last_ns']==t:continue
            i=int(ids[rep]);source=dict(obs.source,point_index=int(obs.point_index[i]),
                point_time_ns=int(obs.point_time_ns[i]),u=int(obs.pixels[i,0]),v=int(obs.pixels[i,1]),
                observation_id=f'{obs.session}/{t}',pose_chain=int(obs.pose_chain),unique_pixels=int(n))
            if r is None:
                r=dict(semantic=UNKNOWN,stable_semantic=UNKNOWN,confidence=0.,probability=[0.]*4,
                    mass=0.,active=True,first_ns=t,last_ns=-1,last_valid_ns=-1,stable_ns=-1,
                    latest_candidate=UNKNOWN,latest_probability=[0.]*4,flags=UNKNOWN_FLAG,total=0,
                    chain=obs.pose_chain,pending_since=-1,first_source=source,latest_source={},stable_source={},
                    switches=0,clear_ns=-1,first_point=obs.xyz[i].tolist(),latest_point=obs.xyz[i].tolist())
                self.records[key]=r
            before=r['semantic'];dt=(t-r['last_ns'])/1e9 if r['last_ns']>=0 else 0.
            reset=r['chain']!=obs.pose_chain or dt>cfg.reobserve_reset_s or not r['active']
            old_mass=0. if reset else min(cfg.max_history_weight,r['mass'])*2**(-dt/cfg.observation_half_life_s)
            weight=max(cfg.minimum_weight,(float(max(p))-.25)/.75)
            posterior=(np.asarray(r['probability'])*old_mass+p*weight)/(old_mass+weight)
            r['mass']=min(cfg.max_history_weight,old_mass+weight)
            latest=int(p.argmax());winner=int(posterior.argmax());order=np.sort(posterior)
            strong=bool(order[-1]>=cfg.confidence_min and order[-1]-order[-2]>=cfg.margin_min)
            po=np.sort(p);latest_strong=bool(po[-1]>=cfg.confidence_min and po[-1]-po[-2]>=cfg.margin_min)
            if reset:self.stats['resets']+=1;r['pending_since']=-1
            flags=0 if latest_strong else UNCERTAIN
            disagreement=latest_strong and latest!=winner
            if disagreement:
                flags|=CONFLICT|PENDING
                if r['pending_since']<0:r['pending_since']=t
            elif latest_strong:r['pending_since']=-1
            # A weak frame contributes little; it does not erase the candidate history.
            timed_out=r['pending_since']>=0 and (t-r['pending_since'])/1e9>cfg.pending_limit_s
            label=winner if strong and not timed_out else UNKNOWN
            if label==UNKNOWN:flags|=UNKNOWN_FLAG|UNCERTAIN
            if not r['active']:self.stats['reactivated']+=1
            r.update(semantic=label,probability=posterior.tolist(),confidence=float(posterior.max()),
                latest_probability=p.tolist(),latest_candidate=latest,flags=flags,last_ns=t,total=r['total']+1,
                chain=obs.pose_chain,latest_source=source,active=True,latest_point=obs.xyz[i].tolist())
            if latest_strong:r['last_valid_ns']=t
            if label!=UNKNOWN and latest_strong and not disagreement:
                r.update(stable_semantic=label,stable_ns=t,stable_source=source)
            if label!=before:
                if before!=UNKNOWN and label!=UNKNOWN:r['switches']+=1;self.stats['switches']+=1
                changed.append(dict(key=list(map(int,key)),old=before,new=label,stamp_ns=t,source=source))
            updates.append(key)
        self.stats['accepted']+=1;self.stats['voxel_observations']+=len(updates)
        return dict(accepted=True,reason=None,updates=updates,changes=changed)

    def clear(self, keys, stamp_ns):
        changed=[]
        for key in keys:
            r=self.records.get(tuple(key))
            if r is not None and r['active']:
                r.update(active=False,clear_ns=int(stamp_ns));changed.append(tuple(key));self.stats['cleared']+=1
        return changed

    def state(self,key,t):
        r=self.records.get(tuple(key))
        if r is None:return None
        s=dict(r);s['flags']=r['flags']|(CLEARED if not r['active'] else 0)
        # Semantic age is based on usable evidence, never refreshed by a weak hit.
        ref=r['last_valid_ns'] if r['last_valid_ns']>=0 else r['first_ns']
        s['age_s']=(t-ref)/1e9
        if s['age_s']>self.config.age_notice_s:s['flags']|=AGED
        return s

    def save(self,path):
        # Stream records: avoid constructing a second GB-sized in-memory JSON tree.
        with open(path,'w') as f:
            f.write(json.dumps(dict(schema='autohar.semantic.v3',config=asdict(self.config),binding=self.binding,
                                    planar=self.planar,last_timestamp_ns=self.last_timestamp_ns,stats=self.stats))+'\n')
            for k,r in self.records.items():f.write(json.dumps(dict(key=list(map(int,k)),**r),separators=(',',':'))+'\n')
