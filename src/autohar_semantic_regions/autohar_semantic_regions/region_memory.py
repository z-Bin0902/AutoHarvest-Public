"""Gated local alignment and bounded region observations; not global SLAM.

Every source scan is read. Only unchanged partition decisions are cached. Repeated
returns are observations, not unique map points. Statistics have a bounded lifetime.
"""
import numpy as np
from .core import UNKNOWN
from .temporal import align_frames
from .region_math import quantiles


def region_classes(f, raw, scores, c):
    """One hypothesis per region, based on supported cell evidence, not point majority."""
    labels = np.full(len(raw),UNKNOWN,dtype=np.uint16)
    output = np.zeros(len(raw),dtype=np.float32)
    evidence = {}
    for rid in np.unique(f['regions']):
        rows = np.flatnonzero(f['regions']==rid)
        known = raw[rows]!=UNKNOWN
        # Equal-area evidence prevents near, densely sampled scan stripes dominating.
        w = np.minimum(f['counts'][rows],c['min_cell_points'])/c['min_cell_points']
        known_fraction = float(w[known].sum()/max(w.sum(),1e-12))
        hist = np.bincount(raw[rows[known]],weights=w[known]*scores[rows[known]],minlength=4)
        best = int(hist.argmax()); purity = float(hist[best]/max(hist.sum(),1e-12))
        if known_fraction >= c['region_min_known_fraction'] and purity >= c['region_vote_purity']:
            labels[rows]=best; output[rows]=min(.85,known_fraction*purity)
        evidence[int(rid)] = dict(known_evidence_fraction=known_fraction,purity=purity,
                                 class_evidence=hist.tolist(),hypothesis=int(labels[rows[0]]))
    return labels,output,evidence


class RegionMemory:
    def __init__(self,c,partition):
        self.c=c;self.partition=partition;self.previous=None
        self.cells={};self.tracks={};self.next_id=1;self.epoch=0
        self.rotation=np.eye(3);self.translation=np.zeros(3)
        self.registration={};self.stamp=0

    def begin(self,ref,stamp):
        # Grid representatives support motion estimation without scanning all points
        # in ICP. Input coordinates and source records remain untouched.
        if len(ref):
            _,idx=np.unique(np.floor(ref/.5).astype(np.int64),axis=0,return_index=True)
            current=ref[np.sort(idx)]
        else:current=ref
        report=dict(alignment_accepted=False,temporal_reset_reason='first_frame')
        transform=None
        if self.previous is not None:
            dt=(stamp-self.previous['stamp'])*1e-9
            if 0<dt<=self.c['temporal_max_gap_s']:
                transform,quality=align_frames(current,self.previous['points'],dt)
                report.update(quality,temporal_reset_reason='none' if transform is not None else 'alignment_rejected')
            else:report['temporal_reset_reason']='nonmonotonic_or_time_gap'
        if transform is None:
            self.rotation=np.eye(3);self.translation=np.zeros(3)
            self.cells.clear();self.tracks.clear();self.partition.clear();self.epoch+=1
        else:
            r,t=transform
            self.translation=self.rotation@t+self.translation
            self.rotation=self.rotation@r
        self.previous=dict(points=current.copy(),stamp=stamp)
        self.registration=report;self.stamp=stamp
        # A stable lattice avoids per-frame grid shifts after accepted registration.
        return np.round(ref@self.rotation.T+self.translation,9)

    def update(self,f,raw,scores,evidence):
        labels=raw.copy();out_scores=scores.copy()
        stable=np.zeros(len(raw),dtype=np.uint32)
        now=self.stamp;expiry=now-int(self.c['region_memory_s']*1e9)
        self.cells={k:v for k,v in self.cells.items() if v[1]>=expiry}
        self.tracks={k:v for k,v in self.tracks.items() if v['last_seen_ns']>=expiry}
        overlap={};rows_by_region={}
        for rid in np.unique(f['regions']):
            rows=np.flatnonzero(f['regions']==rid);rows_by_region[int(rid)]=rows
            candidates={}
            for row in rows:
                old=self.cells.get(tuple(f['keys'][row]))
                if old is not None and old[0] in self.tracks:
                    candidates[old[0]]=candidates.get(old[0],0)+1
            overlap[int(rid)]=candidates
        # One predecessor may supply its ID to only one successor. Other split
        # children receive fresh IDs; mergers keep the strongest-overlap ID.
        choices=[]
        for rid,counts in overlap.items():
            for track,hits in counts.items():
                denominator=min(len(rows_by_region[rid]),self.tracks[track]['cell_count'])
                if hits>=min(3,denominator) and hits/max(denominator,1)>=.35:
                    choices.append((hits,rid,track))
        assignment={};used=set()
        for hits,rid,track in sorted(choices,reverse=True):
            if rid not in assignment and track not in used:
                assignment[rid]=track;used.add(track)
        statistics=[];events=[];associated=held=raw_flips=output_flips=0;id_reused=0
        for rid,rows in rows_by_region.items():
            tid=assignment.get(rid)
            old=None if tid is None else self.tracks[tid]
            if tid is None:
                if self.next_id>=2**32:raise ValueError('region ID space exhausted; restart node')
                tid=self.next_id;self.next_id+=1
            else:id_reused+=len(rows)
            stable[rows]=tid
            values=np.column_stack((f['height'][rows,1],f['z'][rows,1],f['relief'][rows],
                f['intensity'][rows,1],f['intensity'][rows,2]-f['intensity'][rows,0],
                f['z'][rows,2]-f['z'][rows,0],f['up'][rows],
                np.linalg.norm(f['centers'][rows]-self.translation,axis=1)))
            q=quantiles(values).T
            h,z,relief,strength,strength_width,span,normal_up,sensor_range=[
                [float(v) if np.isfinite(v) else None for v in column] for column in q]
            measured=np.array([z[1],relief[1],strength[1],span[1]],dtype=float)
            delta=None if old is None else measured-np.asarray(old['descriptor'],dtype=float)
            structural_change=bool(delta is not None and np.any(np.nan_to_num(np.abs(delta)/np.array([.20,.06,25.,.20]),nan=0.)>1.))
            current=int(raw[rows[0]]);score=float(scores[rows[0]])
            run=1;final=current
            if old is not None:
                associated+=len(rows)
                run=old['pending_frames']+1 if current==old['pending_class'] else 1
                raw_flips+=len(rows)*(current!=old['raw_class'])
                # No unknown fill, no stale class across a measured structural change.
                if current not in (3,UNKNOWN) and old['class_id']!=UNKNOWN and current!=old['class_id'] and not structural_change and run<self.c['temporal_change_frames']:
                    final=old['class_id'];held+=len(rows);score=min(score,old['score'])*.9
                output_flips+=len(rows)*(final!=old['class_id'])
            labels[rows]=final;out_scores[rows]=score
            predecessors=sorted(overlap[rid])
            if len(predecessors)>1:events.append(dict(type='merge',region_id=tid,from_ids=predecessors))
            if old is None and predecessors:events.append(dict(type='split_or_replaced',region_id=tid,from_ids=predecessors))
            if structural_change:events.append(dict(type='feature_change',region_id=tid))
            finite_delta=None if delta is None else [None if not np.isfinite(v) else float(v) for v in delta]
            summary=dict(region_id=tid,frame_region_id=rid,epoch=self.epoch,cell_count=len(rows),
                observed_point_count=int(f['counts'][rows].sum()),observed_area_m2=float(len(rows)*self.c['cell_m']**2),
                centroid_local=f['centers'][rows].mean(axis=0).tolist(),
                bounds_local=[f['centers'][rows].min(axis=0).tolist(),f['centers'][rows].max(axis=0).tolist()],
                observed_z_quantiles=z,ground_relative_height_quantiles=h,roughness_quantiles=relief,
                vertical_thickness_quantiles=span,normal_up_quantiles=normal_up,
                intensity_median_quantiles=strength,intensity_iqr_quantiles=strength_width,
                sensor_range_quantiles=sensor_range,
                descriptor=[None if not np.isfinite(v) else float(v) for v in measured],
                feature_delta=finite_delta,feature_change=structural_change,
                observed_frames=1 if old is None else old['observed_frames']+1,
                first_seen_ns=now if old is None else old['first_seen_ns'],last_seen_ns=now,
                raw_class=current,class_id=final,score=score,pending_class=current,pending_frames=run,
                predecessor_ids=predecessors,**evidence[rid])
            if old is None:
                summary['descriptor_ema']=summary['descriptor']
            else:
                before=np.asarray(old['descriptor_ema'],dtype=float)
                ema=np.where(np.isfinite(before),.7*before+.3*measured,measured)
                summary['descriptor_ema']=[None if not np.isfinite(v) else float(v) for v in ema]
            self.tracks[tid]=summary;statistics.append(summary)
            for row in rows:self.cells[tuple(f['keys'][row])]=(tid,now)
        # Bound unobserved history. Do not remove points from the current output.
        if len(self.cells)>self.c['region_memory_cells']:
            ordered=sorted(self.cells,key=lambda k:self.cells[k][1],reverse=True)
            self.cells={k:self.cells[k] for k in ordered[:self.c['region_memory_cells']]}
        active={v[0] for v in self.cells.values()}
        self.tracks={k:v for k,v in self.tracks.items() if k in active}
        report=dict(self.registration,region_epoch=self.epoch,tracked_regions=len(statistics),
            region_id_reused_cells=id_reused,region_history_cells=len(self.cells),region_events=events,
            temporal_associated_cells=associated,temporal_held_cells=held,
            temporal_raw_flip_cells=raw_flips,temporal_output_flip_cells=output_flips)
        return labels,out_scores,stable,statistics,report
