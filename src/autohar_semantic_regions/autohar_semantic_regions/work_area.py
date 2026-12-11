"""Four agricultural work-area hypotheses from local geometry; not trained semantics."""
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from .core import UNKNOWN, grouped_quartiles
from .boundary_graph import boundary_graph, inherited_xy_boundaries
from pkg_harvester_localization.harvest_map import mount_rotation

CLASS_NAMES = ['未收获的水稻', '道路', '已经收获的区域', '其他']
PALETTE = np.array([[46,160,67],[55,126,184],[230,174,45],[180,70,160]],dtype=np.uint32)
DEFAULTS = dict(cell_m=.25, context_radius_m=.9, context_neighbors=32,
    min_cell_points=8, ground_seed_relief_m=.05, ground_seed_span_m=.20,
    ground_max_slope=.5, ground_max_distance_m=3., ground_min_seeds=8,
    road_relief_m=.045, road_height_m=.22, harvest_relief_m=.22,
    harvest_height_m=.48, crop_min_height_m=.35, crop_max_height_m=1.65,
    other_height_m=1.8, temporal_max_gap_s=1.2, temporal_match_m=.45,
    temporal_change_frames=2, boundary_min_points=3, boundary_height_m=.20,
    boundary_intensity=25., boundary_relief_m=.06, region_vote_purity=.75, region_min_known_fraction=.5, hierarchy_enabled=0, coarse_cell_m=2., split_min_cells=8,
    merge_feature_span=2., reuse_feature_fraction=.10, region_memory_s=3., region_memory_cells=40000)


def checked_settings(values=None):
    c=dict(DEFAULTS); c.update(values or {})
    if set(c)!=set(DEFAULTS) or not all(np.isfinite(v) for v in c.values()):
        raise ValueError('unknown or nonfinite work-area setting')
    for key in ['context_neighbors','min_cell_points','ground_min_seeds','temporal_change_frames','boundary_min_points']:
        if c[key]!=int(c[key]): raise ValueError(key+' must be integer')
        c[key]=int(c[key])
    if not .25<=c['cell_m']<=1 or not c['cell_m']<=c['context_radius_m']<=2:
        raise ValueError('invalid spatial scale')
    if not 4<=c['context_neighbors']<=64 or not 3<=c['min_cell_points']<=100 or not 4<=c['ground_min_seeds']<=100:
        raise ValueError('invalid support limits')
    if not 1<=c['temporal_change_frames']<=5 or not 0<c['temporal_max_gap_s']<=3 or not 0<c['temporal_match_m']<=1:
        raise ValueError('invalid temporal limits')
    if not .005<=c['ground_seed_relief_m']<=.2 or not .02<=c['ground_seed_span_m']<=.5 or not .05<=c['ground_max_slope']<=1 or not .5<=c['ground_max_distance_m']<=6:
        raise ValueError('invalid ground limits')
    if not 0<c['road_relief_m']<c['harvest_relief_m']<=.5 or not 0<c['road_height_m']<c['harvest_height_m']<c['crop_max_height_m']<=3:
        raise ValueError('invalid class limits')
    if not 0<c['crop_min_height_m']<c['crop_max_height_m']<c['other_height_m']<=5:
        raise ValueError('invalid vegetation/structure limits')
    if not 3<=c['boundary_min_points']<=50 or not .05<=c['boundary_height_m']<=1 or not 1<=c['boundary_intensity']<=255 or not .01<=c['boundary_relief_m']<=.5:
        raise ValueError('invalid boundary limits')
    if not .5<=c['region_vote_purity']<=1 or not .25<=c['region_min_known_fraction']<=1:raise ValueError('invalid region vote limits')
    ratio=c['coarse_cell_m']/c['cell_m']
    if c['hierarchy_enabled'] not in (0,1) or ratio!=int(ratio) or int(ratio) not in (2,4,8,16):raise ValueError('invalid hierarchy scale')
    if not 4<=c['split_min_cells']<=64 or int(c['split_min_cells'])!=c['split_min_cells']:raise ValueError('invalid split support')
    if not 1<=c['merge_feature_span']<=4 or not 0<=c['reuse_feature_fraction']<=.25:raise ValueError('invalid region consistency')
    if not .1<=c['region_memory_s']<=10 or not 100<=c['region_memory_cells']<=100000 or int(c['region_memory_cells'])!=c['region_memory_cells']:raise ValueError('invalid region memory')
    c['region_memory_cells']=int(c['region_memory_cells'])
    return c


def _quantile(values, inverse, n, q):
    order=np.lexsort((values,inverse)); v=values[order]
    counts=np.bincount(inverse,minlength=n); starts=np.cumsum(counts)-counts
    pos=(counts-1)*q; lo=np.floor(pos).astype(int); hi=np.ceil(pos).astype(int)
    return v[starts+lo]*(1-(pos-lo))+v[starts+hi]*(pos-lo)


def surface_features(ref, intensity, c, result=None, partition=None):
    keys,inv,counts=np.unique(np.floor(ref[:,:2]/c['cell_m']+1e-9).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    n=len(keys); means=np.zeros((n,3)); cov=np.zeros((n,3,3))
    if not n:return dict(centers=means,inverse=inv,counts=counts,keys=keys,regions=np.empty(0,dtype=np.uint32),boundary_edges=np.empty((0,2),dtype=int),boundary_cells=np.empty(0,dtype=bool),boundary_report={})
    for a in range(3):means[:,a]=np.bincount(inv,weights=ref[:,a],minlength=n)/counts
    delta=ref-means[inv]
    for a in range(3):
        for b in range(3):cov[:,a,b]=np.bincount(inv,weights=delta[:,a]*delta[:,b],minlength=n)/counts
    z=np.column_stack([_quantile(ref[:,2],inv,n,q) for q in [.1,.5,.9]])
    values=np.full(len(ref),np.nan) if intensity is None else intensity.copy()
    values[values<0]=np.nan
    iq,ic=grouped_quartiles(values,inv,n)
    if c['hierarchy_enabled']:
        from .multiscale import MultiscalePartition
        partition=partition if partition is not None else MultiscalePartition()
        graph=partition.build(keys,means,cov,counts,z,iq,ic,c);within=0
    else:
        inherited,within=(None,0) if result is None else inherited_xy_boundaries(result,inv)
        graph=boundary_graph(keys,means,cov,counts,z,iq,ic,c,inherited)
    graph['boundary_report']['inherited_within_column_cuts']=within
    idx=graph.pop('context_indices');valid=graph.pop('context_allowed');safe=np.minimum(idx,n-1)
    support_counts=np.sum(counts[safe]*valid,axis=1)
    # Cap density weights so a densely sampled scan stripe cannot dominate context.
    weights=np.minimum(counts[safe],40)*valid; weights=weights/np.maximum(weights.sum(axis=1,keepdims=True),1)
    center=np.sum(weights[:,:,None]*means[safe],axis=1); d=means[safe]-center[:,None,:]
    pooled=np.sum(weights[:,:,None,None]*(cov[safe]+d[:,:,:,None]*d[:,:,None,:]),axis=1)
    eigen,vectors=np.linalg.eigh(pooled);eigen=np.maximum(eigen,0)
    normals=vectors[:,:,0];planarity=(eigen[:,1]-eigen[:,0])/np.maximum(eigen[:,2],1e-12)
    relief=np.full(n,np.nan); xy=pooled[:,:2,:2]
    good=(np.linalg.eigvalsh(xy)[:,0]>.0025)&(counts>=c['boundary_min_points'])&(support_counts>=c['min_cell_points'])
    if np.any(good):
        slope=np.linalg.solve(xy[good],pooled[good,:2,2])
        relief[good]=np.sqrt(np.maximum(0,pooled[good,2,2]-np.sum(pooled[good,2,:2]*slope,axis=1)))
    return dict(keys=keys,inverse=inv,counts=counts,centers=means,z=z,
                intensity=iq,intensity_counts=ic,normals=normals,planarity=planarity,relief=relief,support_counts=support_counts,**graph)


def estimate_ground(f,c):
    """Lower-envelope trend plus nearby smooth supported ground seeds; no mount height."""
    n=len(f['centers']);ground=np.full(n,np.nan);normal=np.array([0.,0.,1.])
    info=dict(ground_seed_count=0,ground_supported_cells=0,ground_model='lower-envelope trend with local smooth seeds')
    if n<c['ground_min_seeds']:return ground,normal,info
    x=np.column_stack([f['centers'][:,:2],np.ones(n)]);y=f['z'][:,0]
    usable=(f['counts']>=c['boundary_min_points'])&(f['support_counts']>=c['min_cell_points'])&np.isfinite(f['relief'])
    if usable.sum()<c['ground_min_seeds']:return ground,normal,info
    a=x[usable];b=y[usable];coef=np.linalg.lstsq(a,b,rcond=None)[0]
    # Asymmetric IRLS estimates a low trend instead of fitting the canopy mean.
    for _ in range(8):
        residual=b-a@coef; w=np.where(residual>=0,.15,.85)/np.maximum(np.abs(residual),.04)
        coef=np.linalg.lstsq(a*np.sqrt(w[:,None]),b*np.sqrt(w),rcond=None)[0]
    if np.linalg.norm(coef[:2])>c['ground_max_slope']:return ground,normal,info
    normal=np.r_[-coef[:2],1.];normal/=np.linalg.norm(normal)
    up=np.abs(f['normals']@normal);base=x@coef;offset=y-base
    seeds=usable&(f['relief']<=c['ground_seed_relief_m'])&((f['z'][:,2]-f['z'][:,0])<=c['ground_seed_span_m'])&(up>=.85)&(offset>=-.25)&(offset<=.35)
    seeds=np.flatnonzero(seeds);info['ground_seed_count']=len(seeds)
    if len(seeds)<c['ground_min_seeds']:return ground,normal,info
    xy=f['centers'][seeds,:2]
    if np.linalg.eigvalsh(np.cov(xy.T))[0]<.08:return ground,normal,info
    dist,idx=cKDTree(xy).query(f['centers'][:,:2],k=min(12,len(seeds)),distance_upper_bound=c['ground_max_distance_m'])
    valid=idx<len(seeds);safe=np.minimum(idx,len(seeds)-1)
    weights=np.exp(-.5*(np.minimum(dist,100)/1.5)**2)*valid
    supported=(valid.sum(axis=1)>=4)&(dist[:,0]<=c['ground_max_distance_m'])
    correction=np.sum(weights*offset[seeds[safe]],axis=1)/np.maximum(weights.sum(axis=1),1e-12)
    ground[supported]=base[supported]+correction[supported]
    info.update(ground_supported_cells=int(supported.sum()),ground_trend_coefficients=coef.tolist())
    return ground,normal,info


def decide_classes(f, ground, ground_normal, c):
    n=len(f['centers']);labels=np.full(n,UNKNOWN,dtype=np.uint16);scores=np.zeros(n,dtype=np.float32)
    if not n:return labels,scores,dict(height=np.empty((0,3)),up=np.empty(0))
    height=f['z']-ground[:,None];span=f['z'][:,2]-f['z'][:,0]
    up=np.abs(f['normals']@ground_normal);rough=f['relief']
    enough=(f['counts']>=c['boundary_min_points'])&(f['support_counts']>=c['min_cell_points'])&np.isfinite(rough)
    supported=enough&np.isfinite(ground)&(height[:,1]>=-.3)
    # Elevated roofs and vertical facades are not roads just because they are flat.
    vertical=(f['counts']>=c['min_cell_points'])&(up<.5)&(f['planarity']>.45)&(span>.45)
    raised_flat=supported&(height[:,1]>.6)&(rough<.055)&(span<.24)&(up>.85)
    tall=supported&((height[:,2]>c['other_height_m'])|(span>1.5))
    other=vertical|raised_flat|tall
    road=supported&~other&(np.abs(height[:,1])<.15)&(height[:,2]<c['road_height_m'])&(rough<c['road_relief_m'])&(up>.90)&(span<.20)
    harvested=supported&~other&~road&(height[:,2]<c['harvest_height_m'])&(rough>=c['road_relief_m'])&(rough<=c['harvest_relief_m'])&(up>.65)&(span<.65)
    crop=supported&~other&~road&(height[:,2]>=c['crop_min_height_m'])&(height[:,2]<=c['crop_max_height_m'])&(rough>=.055)&(span>=.15)&(span<=1.3)&(up>.5)
    # Overlapping evidence is unresolved, not assigned by statement order.
    conflict=crop&harvested;crop&=~conflict;harvested&=~conflict
    for mask,label,score in [(crop,0,.72),(road,1,.82),(harvested,2,.70),(other,3,.85)]:
        labels[mask]=label;scores[mask]=score
    # Return strength affects evidence confidence and later association gates, not a universal material threshold.
    texture=f['intensity'][:,2]-f['intensity'][:,0]
    observed=(f['intensity_counts']>=3)&np.isfinite(texture)
    scores[observed]*=(.85+.15*np.exp(-texture[observed]/80.))
    return labels,scores,dict(height=height,up=up,rule_conflict=conflict)


def regional_evidence(f,raw,scores,c):
    """Resolve ambiguous ground-supported cells only inside their protected region."""
    labels=raw.copy();out=scores.copy();inferred=np.zeros(len(raw),dtype=bool)
    for region in np.unique(f['regions']):
        rows=np.flatnonzero(f['regions']==region);known=raw[rows]!=UNKNOWN
        weight=np.minimum(f['counts'][rows],40).astype(float)
        if weight[known].sum()<c['region_min_known_fraction']*weight.sum():continue
        hist=np.bincount(raw[rows[known]],weights=weight[known]*scores[rows[known]],minlength=4)
        winner=int(hist.argmax())
        if hist[winner]<c['region_vote_purity']*hist.sum():continue
        accept=rows[f['rule_conflict'][rows]&np.isfinite(f['ground'][rows])]
        if winner not in (0,2) or not len(accept):continue
        labels[accept]=winner;out[accept]=.6;inferred[accept]=True
    return labels,out,inferred


class WorkAreaPipeline:
    def __init__(self,settings=None):
        from .temporal import TemporalClasses
        from .multiscale import MultiscalePartition
        from .region_memory import RegionMemory
        self.settings=checked_settings(settings);self.temporal=TemporalClasses(self.settings)
        self.partition=MultiscalePartition();self.memory=RegionMemory(self.settings,self.partition)

    def process(self,result,geometry,stamp_ns,intensity=None):
        start=perf_counter();selected=result['selected']
        # Stabilize neighbour ties after equivalent rigid transforms; source records stay untouched.
        ref=np.round(result['xyz'][selected]@mount_rotation(geometry).T,9)
        strength=None if intensity is None else np.asarray(intensity,dtype=float)[selected]
        hierarchical=bool(self.settings['hierarchy_enabled'])
        phase=perf_counter();timing={}
        if hierarchical:ref=self.memory.begin(ref,int(stamp_ns))
        timing['local_alignment_ms']=(perf_counter()-phase)*1000;phase=perf_counter()
        f=surface_features(ref,strength,self.settings,result,self.partition);n=len(f['centers'])
        timing['surface_partition_ms']=(perf_counter()-phase)*1000;phase=perf_counter()
        if hierarchical:
            f['frame_to_local_rotation']=self.memory.rotation.copy()
            f['frame_to_local_translation']=self.memory.translation.copy()
        evidence={};statistics=[]
        if n:
            ground,normal,ground_info=estimate_ground(f,self.settings)
            raw,score,extra=decide_classes(f,ground,normal,self.settings);f.update(extra,ground=ground)
            if hierarchical:
                from .region_memory import region_classes
                f['cell_hypotheses']=raw.copy()
                raw,score,evidence=region_classes(f,raw,score,self.settings);inferred=raw!=f['cell_hypotheses']
            else:raw,score,inferred=regional_evidence(f,raw,score,self.settings)
        else:
            raw=np.empty(0,dtype=np.uint16);score=np.empty(0,dtype=np.float32)
            f.update(height=np.empty((0,3)),up=np.empty(0),relief=np.empty(0),intensity=np.empty((0,3)))
            ground_info=dict(ground_seed_count=0,ground_supported_cells=0);inferred=np.empty(0,dtype=bool)
        timing['ground_classification_ms']=(perf_counter()-phase)*1000;phase=perf_counter()
        if hierarchical:
            stable,stable_score,region_ids,statistics,temporal=self.memory.update(f,raw,score,evidence)
        else:
            stable,stable_score,temporal=self.temporal.update(f,raw,score,int(stamp_ns));region_ids=f['regions']
        timing['region_memory_ms']=(perf_counter()-phase)*1000;phase=perf_counter()
        labels=np.full(len(result['xyz']),UNKNOWN,dtype=np.uint16);raw_points=labels.copy();scores=np.zeros(len(labels),dtype=np.float32);raw_scores=scores.copy()
        labels[selected]=stable[f['inverse']];raw_points[selected]=raw[f['inverse']];scores[selected]=stable_score[f['inverse']];raw_scores[selected]=score[f['inverse']]
        status=result['status'].copy();status[labels!=UNKNOWN]=6;status[(labels!=raw_points)&(labels!=UNKNOWN)]=7
        point_regions=np.zeros(len(labels),dtype=np.uint32);point_regions[selected]=region_ids[f['inverse']]
        counts={name:int((labels==i).sum()) for i,name in enumerate(CLASS_NAMES)}
        timing['point_label_expansion_ms']=(perf_counter()-phase)*1000
        report=dict(work_area_ms=(perf_counter()-start)*1000,work_area_stage_ms=timing,work_area_class_counts=counts,
            work_area_unknown_points=int((labels==UNKNOWN).sum()),work_area_known_fraction=float((labels!=UNKNOWN).sum()/max(len(selected),1)),
            work_area_classifier=('coarse-to-fine region evidence and bounded local tracking' if hierarchical else 'boundary-constrained cell rules')+'; untrained hypotheses, not calibrated probabilities',
            region_resolved_conflict_cells=int(inferred.sum()),**f['boundary_report'],**ground_info,**temporal)
        return dict(labels=labels,raw_labels=raw_points,raw_scores=raw_scores,scores=scores,status=status,features=f,point_regions=point_regions,
                    cell_labels=stable,cell_raw_labels=raw,region_statistics=statistics,cell_region_ids=region_ids,report=report)
