"""Short-lived class hysteresis after gated local frame alignment; not SLAM or tracking IDs."""
import numpy as np
from scipy.spatial import cKDTree
UNKNOWN=65535


def align_frames(previous,current,dt):
    info=dict(alignment_accepted=False,alignment_reason='insufficient_points')
    if min(len(previous),len(current))<40:return None,info
    def bounded(a):return a[np.linspace(0,len(a)-1,min(2000,len(a)),dtype=int)]
    a=bounded(previous);b=bounded(current)
    if min(np.linalg.eigvalsh(np.cov(a.T))[-2],np.linalg.eigvalsh(np.cov(b.T))[-2])<.1:
        info['alignment_reason']='degenerate_support';return None,info
    tree=cKDTree(b);rotation=np.eye(3);translation=np.zeros(3)
    for _ in range(12):
        moved=a@rotation.T+translation;distance,index=tree.query(moved)
        limit=min(1.2,float(np.quantile(distance,.8))+.02);keep=distance<=limit
        if keep.sum()<30:return None,info
        x=moved[keep];y=b[index[keep]];mx=x.mean(axis=0);my=y.mean(axis=0)
        u,_,vt=np.linalg.svd((x-mx).T@(y-my));step=vt.T@u.T
        if np.linalg.det(step)<0:vt[-1]*=-1;step=vt.T@u.T
        offset=my-step@mx
        rotation=step@rotation;translation=step@translation+offset
        if np.linalg.norm(offset)<1e-4 and np.linalg.norm(step-np.eye(3))<1e-4:break
    moved=a@rotation.T+translation;distance,_=tree.query(moved)
    reverse,_=cKDTree(moved).query(b);keep=distance<.5
    overlap=min(float(keep.mean()),float((reverse<.5).mean()))
    rmse=float(np.sqrt(np.mean(distance[keep]**2))) if keep.any() else float('inf')
    angle=float(np.rad2deg(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1))))
    accept=overlap>=.45 and rmse<=.20 and np.linalg.norm(translation)<=2*dt+.25 and angle<=20*dt+5
    info.update(alignment_accepted=bool(accept),alignment_reason='accepted' if accept else 'quality_or_motion_gate',
                alignment_overlap=overlap,alignment_rmse_m=rmse,alignment_rotation_deg=angle,
                alignment_translation_m=float(np.linalg.norm(translation)))
    return (rotation,translation) if accept else None,info


class TemporalClasses:
    def __init__(self,settings):
        self.c=settings;self.previous=None

    def update(self,f,raw,scores,stamp_ns):
        labels=raw.copy();output_scores=scores.copy();pending=raw.copy();runs=np.ones(len(raw),dtype=np.uint8)
        info=dict(temporal_associated_cells=0,temporal_held_cells=0,temporal_reset_reason='first_frame',
                  temporal_raw_flip_cells=0,temporal_output_flip_cells=0)
        prev=self.previous
        if prev is not None:
            dt=(stamp_ns-prev['stamp_ns'])*1e-9
            if not 0<dt<=self.c['temporal_max_gap_s']:
                info['temporal_reset_reason']='nonmonotonic_or_time_gap'
            else:
                transform,registration=align_frames(prev['centers'],f['centers'],dt);info.update(registration)
                info['temporal_reset_reason']='none' if transform is not None else 'alignment_rejected'
                if transform is not None and len(raw):
                    rotation,translation=transform;moved=prev['centers']@rotation.T+translation
                    dist,index=cKDTree(moved).query(f['centers'])
                    _,reverse=cKDTree(f['centers']).query(moved)
                    mutual=reverse[index]==np.arange(len(raw))
                    # Height/shape changes reject stale associations, including a newly seen obstacle or harvest change.
                    height_ok=np.abs(f['height'][:,1]-prev['height'][index,1])<.25
                    shape_ok=np.abs(f['relief']-prev['relief'][index])<.12
                    i=f['intensity'][:,1];j=prev['intensity'][index,1]
                    intensity_ok=~(np.isfinite(i)&np.isfinite(j))|(np.abs(i-j)<=40.)
                    boundary_ok=~f.get('boundary_cells',np.zeros(len(raw),dtype=bool))&~prev['boundary_cells'][index]
                    match=boundary_ok&(dist<=self.c['temporal_match_m'])&mutual&height_ok&shape_ok&intensity_ok&(raw!=UNKNOWN)&(prev['labels'][index]!=UNKNOWN)
                    rows=np.flatnonzero(match);old=index[rows]
                    info['temporal_associated_cells']=len(rows)
                    if len(rows):
                        changed=raw[rows]!=prev['labels'][old]
                        consistent=prev['pending'][old]==raw[rows]
                        runs[rows]=np.where(consistent,np.minimum(prev['runs'][old].astype(int)+1,255),1)
                        # New "other" structure is never hidden to keep the display stable.
                        hold=changed&(runs[rows]<self.c['temporal_change_frames'])&(raw[rows]!=3)
                        held=rows[hold];labels[held]=prev['labels'][old[hold]]
                        output_scores[held]=np.minimum(scores[held],prev['scores'][old[hold]])*.9
                        info['temporal_held_cells']=len(held)
                        info['temporal_raw_flip_cells']=int((raw[rows]!=prev['raw'][old]).sum())
                        info['temporal_output_flip_cells']=int((labels[rows]!=prev['labels'][old]).sum())
        # Unknowns stay unknown; only the immediately previous processed frame is stored.
        self.previous=dict(stamp_ns=stamp_ns,centers=f['centers'].copy(),height=f['height'].copy(),
                           relief=f['relief'].copy(),intensity=f['intensity'].copy(),raw=raw.copy(),
                           labels=labels.copy(),scores=output_scores.copy(),pending=pending,runs=runs,
                           boundary_cells=f.get('boundary_cells',np.zeros(len(raw),dtype=bool)).copy())
        return labels,output_scores,info
