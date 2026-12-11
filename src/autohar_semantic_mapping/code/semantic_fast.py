"""Vectorized arithmetic for semantic_v3; identical per-image update rules."""
from collections import OrderedDict
import numpy as np
from semantic_v3 import SemanticMap as ReferenceMap,UpdateConfig,UNKNOWN,UNKNOWN_FLAG,UNCERTAIN,CONFLICT,PENDING
from semantic_core import PersistentSemanticMap,FusionConfig,aggregate_frame

class SemanticMap(ReferenceMap):
    def observe(self,obs):
        ids=PersistentSemanticMap(FusionConfig(),**self.binding)._validate(obs)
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
        keys,p,counts,reps=aggregate_frame(xyz,obs.probability[ids],obs.pixels[ids],self.config.voxel_m)
        key_list=list(map(tuple,keys.tolist()));records=[self.records.get(k) for k in key_list]
        valid=np.array([r is None or r['last_ns']!=obs.timestamp_ns for r in records])
        p=p[valid];counts=counts[valid];reps=reps[valid];keys=keys[valid]
        key_list=[k for k,v in zip(key_list,valid) if v];records=[r for r,v in zip(records,valid) if v]
        self.packets[obs.packet_id]=None
        while len(self.packets)>512:self.packets.popitem(last=False)
        self.last_timestamp_ns=int(obs.timestamp_ns);t=int(obs.timestamp_ns);cfg=self.config
        if not len(p):
            self.stats['accepted']+=1
            return dict(accepted=True,reason=None,updates=[],changes=[])
        previous=np.array([r['semantic'] if r else UNKNOWN for r in records])
        oldp=np.array([r['probability'] if r else [0.]*4 for r in records])
        mass=np.array([r['mass'] if r else 0. for r in records])
        dt=np.array([(t-r['last_ns'])/1e9 if r else 0. for r in records])
        reset=np.array([bool(r and (r['chain']!=obs.pose_chain or not r['active'])) for r in records])|(dt>cfg.reobserve_reset_s)
        oldmass=np.minimum(cfg.max_history_weight,mass)*np.exp2(-dt/cfg.observation_half_life_s);oldmass[reset]=0.
        weight=np.maximum(cfg.minimum_weight,(p.max(1)-.25)/.75)
        posterior=(oldp*oldmass[:,None]+p*weight[:,None])/(oldmass+weight)[:,None]
        masses=np.minimum(cfg.max_history_weight,oldmass+weight).tolist();confidence=posterior.max(1).tolist()
        latest=p.argmax(1);winner=posterior.argmax(1);order=np.sort(posterior,axis=1);po=np.sort(p,axis=1)
        strong=(order[:,-1]>=cfg.confidence_min)&(order[:,-1]-order[:,-2]>=cfg.margin_min)
        latest_strong=(po[:,-1]>=cfg.confidence_min)&(po[:,-1]-po[:,-2]>=cfg.margin_min)
        disagreement=latest_strong&(latest!=winner)
        pending=np.array([r['pending_since'] if r else -1 for r in records],np.int64);pending[reset]=-1
        pending[disagreement&(pending<0)]=t;pending[latest_strong&~disagreement]=-1
        timeout=(pending>=0)&((t-pending)/1e9>cfg.pending_limit_s)
        labels=np.where(strong&~timeout,winner,UNKNOWN)
        flags=np.where(latest_strong,0,UNCERTAIN)|np.where(disagreement,CONFLICT|PENDING,0)|np.where(labels==UNKNOWN,UNKNOWN_FLAG|UNCERTAIN,0)
        point_ids=ids[reps];points=obs.xyz[point_ids].tolist();pixels=obs.pixels[point_ids].tolist()
        indices=obs.point_index[point_ids].tolist();times=obs.point_time_ns[point_ids].tolist()
        ps=p.tolist();post=posterior.tolist();latest=latest.tolist();labels=labels.tolist();flags=flags.tolist();pending=pending.tolist()
        changes=[];observation_id=f'{obs.session}/{t}';chain=int(obs.pose_chain)
        for j,(key,r) in enumerate(zip(key_list,records)):
            source=dict(obs.source,point_index=indices[j],point_time_ns=times[j],u=pixels[j][0],v=pixels[j][1],
                observation_id=observation_id,pose_chain=chain,unique_pixels=int(counts[j]))
            if r is None:
                r=dict(semantic=UNKNOWN,stable_semantic=UNKNOWN,confidence=0.,probability=[0.]*4,mass=0.,active=True,
                    first_ns=t,last_ns=-1,last_valid_ns=-1,stable_ns=-1,latest_candidate=UNKNOWN,latest_probability=[0.]*4,
                    flags=UNKNOWN_FLAG,total=0,chain=chain,pending_since=-1,first_source=source,latest_source={},
                    stable_source={},switches=0,clear_ns=-1,first_point=points[j],latest_point=points[j])
                self.records[key]=r
            if not r['active']:self.stats['reactivated']+=1
            label=labels[j]
            r.update(semantic=label,probability=post[j],confidence=confidence[j],mass=masses[j],
                latest_probability=ps[j],latest_candidate=latest[j],flags=flags[j],last_ns=t,total=r['total']+1,
                chain=chain,latest_source=source,active=True,latest_point=points[j],pending_since=pending[j])
            if latest_strong[j]:r['last_valid_ns']=t
            if label!=UNKNOWN and latest_strong[j] and not disagreement[j]:r.update(stable_semantic=label,stable_ns=t,stable_source=source)
            if label!=previous[j]:
                if previous[j]!=UNKNOWN and label!=UNKNOWN:r['switches']+=1;self.stats['switches']+=1
                changes.append(dict(key=list(key),old=int(previous[j]),new=label,stamp_ns=t,
                    source={k:source[k] for k in ['camera_stamp_ns','lidar_stamp_ns','point_index','point_time_ns','u','v','observation_id']}))
        self.stats['resets']+=int(reset.sum());self.stats['accepted']+=1;self.stats['voxel_observations']+=len(key_list)
        return dict(accepted=True,reason=None,updates=key_list,changes=changes)
