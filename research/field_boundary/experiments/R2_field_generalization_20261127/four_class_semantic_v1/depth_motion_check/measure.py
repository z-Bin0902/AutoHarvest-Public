"""Southern validation-only geometry audit. All depth predictions use sensor data."""
import collections
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
DS = OUT.parent
PIX = DS / 'pixel_early_fusion80'
sys.path.insert(0, str(DS/'motion_semantic_prior80'))
from motion_geometry import PastMotion, fusion, navigation, rec
sys.path.insert(0, str(PIX))
from depth_layers import local_depth

HEIGHT, WIDTH = 320, 416
RULES = json.loads((PIX/'protocol.json').read_bytes())
WINDOW_NS = 500_000_000
MAX_SWEEPS = 3
cv2.setNumThreads(1)

def sampled_rows():
    groups = collections.defaultdict(list)
    for line in (DS/'validation.jsonl').read_text().splitlines():
        row = json.loads(line)
        assert row['work_area']=='nov_south'
        groups[row['session']].append(row)
    rows = []
    for s in sorted(groups):
        group = sorted(groups[s],key=lambda r:r['camera_stamp_ns'])
        idx = np.linspace(0,len(group)-1,min(4,len(group))).round().astype(int)
        rows.extend(group[i] for i in idx)
    assert len(groups)==8 and len(rows)==26
    return rows

def rasterize(uv, depths):
    xy=np.floor((uv+.5)*[WIDTH/fusion.W,318/fusion.H]).astype(np.int64)
    xy[:,1]+=1
    z=np.asarray(depths,np.float32).reshape(-1)
    ok=(xy[:,0]>=0)&(xy[:,0]<WIDTH)&(xy[:,1]>=1)&(xy[:,1]<HEIGHT-1)&(z>.5)&(z<49.9)&np.isfinite(z)
    cells=xy[ok,1]*WIDTH+xy[ok,0]
    nearest=np.full(HEIGHT*WIDTH,np.inf,np.float32)
    np.minimum.at(nearest,cells,z[ok])
    nearest[~np.isfinite(nearest)]=0
    return nearest.reshape(HEIGHT,WIDTH)

def project_sweep(xyz):
    _,uv,_,z=fusion.project(xyz)
    return rasterize(uv,z)

def merge_nearest(a,b):
    return np.where((b>0)&((a==0)|(b<a)),b,a)

def historical(record,motion):
    tc=record['camera_stamp_ns']; current=record['source']['lidar']; receipt=record['source']['camera']['receipt_ns']
    refs=rec.near(record['session'],rec.LID,tc,WINDOW_NS)
    refset={}
    for r in refs:
        if ((r['db'],r['id']) != (current['db'],current['id']) and
            tc-WINDOW_NS<=r['stamp_ns']<min(tc,record['lidar_stamp_ns']) and r['receipt_ns']<=receipt):
            refset.setdefault(r['stamp_ns'],r)
    dest=motion.pose(tc)
    aligned=np.zeros((HEIGHT,WIDTH),np.float32); same=aligned.copy()
    used=[]; depth_by_scan=[]; issues=collections.Counter()
    for stamp,ref in sorted(refset.items(),reverse=True):
        scan,_=rec.fetch(ref,rec.PointCloud2,rec.LID)
        points,times,_,_=rec.color.prepare_scan(scan)
        if not len(times) or times.max()>min(tc,record['lidar_stamp_ns']) or times.min()<tc-WINDOW_NS:
            issues['incomplete or outside window']+=1
            continue
        try:
            origins,rotations=motion.poses(times)
        except rec.PoseSupportError as e:
            issues[str(e)]+=1
            continue
        xyz=points[:,:3]
        world=origins+rotations.apply(xyz)
        local=(world-dest[:3,3]) @ dest[:3,:3]
        depth_by_scan.append(project_sweep(local))
        aligned=merge_nearest(aligned,depth_by_scan[-1])
        same=merge_nearest(same,project_sweep(xyz))
        used.append(dict(header=stamp,last_return=int(times.max()),receipt=ref['receipt_ns'],message=ref['id'],shard=Path(ref['db']).name,
                         sensor_age_ms=(tc-stamp)/1e6))
        if len(used)==MAX_SWEEPS: break
    corroborated=np.zeros_like(aligned)
    if len(depth_by_scan)>=2:
        stack=np.stack(depth_by_scan)
        observed=stack>0
        low=np.min(np.where(observed,stack,np.inf),axis=0)
        high=stack.max(axis=0)
        take=(observed.sum(axis=0)>=2)&(high-low<=.5)
        # The list is newest first. Keep an actual depth represented by the newest supporting sweep.
        y,x=np.nonzero(take)
        first=observed.argmax(axis=0)
        corroborated[y,x]=stack[first[y,x],y,x]
    assert not np.any((corroborated>0)&(aligned==0))
    return aligned,same,corroborated,used,dict(issues)

def image_depth(folder,record,motion,previous_ref=None,previous_gray=None):
    out=np.zeros((HEIGHT,WIDTH),np.float32)
    info={'available':False,'tracked':0,'pass_angle':0,'triangulated':0}
    previous=record['previous'] if previous_ref is None else previous_ref
    current=record['source']['camera']
    if not previous or (previous_gray is None and not (folder/'previous.png').exists()):
        info['reason']='no previous RGB'
        return out,info
    tp=previous.get('stamp_ns',previous.get('header_ns'))
    rp=previous.get('receipt_ns',previous.get('recorder_ns'))
    tc=record['camera_stamp_ns']
    if tp>=tc or rp>current['receipt_ns']:
        info['reason']='previous RGB not available on time'
        return out,info
    try:
        T=fusion.T @ np.linalg.solve(motion.pose(tp),motion.pose(tc)) @ np.linalg.inv(fusion.T)
    except rec.PoseSupportError as e:
        info['reason']=str(e)
        return out,info
    R=T[:3,:3];t=T[:3,3]
    info.update(available=True,baseline_m=float(np.linalg.norm(t)),dt_ms=(tc-tp)/1e6)
    curr=cv2.imread(str(folder/'image.png'),cv2.IMREAD_GRAYSCALE)
    prev=cv2.imread(str(folder/'previous.png'),cv2.IMREAD_GRAYSCALE) if previous_gray is None else previous_gray
    assert curr.shape==prev.shape==(fusion.H,fusion.W)
    corners=cv2.goodFeaturesToTrack(curr,2500,.01,8,blockSize=7)
    if corners is None:return out,info
    lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    nxt,ok,photo=cv2.calcOpticalFlowPyrLK(curr,prev,corners,None,**lk)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(prev,curr,nxt,None,**lk)
    xy=corners[:,0]; uv=nxt[:,0]
    good=(ok[:,0]>0)&(ok2[:,0]>0)&(photo[:,0]<=20)&(np.linalg.norm(back[:,0]-xy,axis=1)<=1)
    good&=(uv[:,0]>=0)&(uv[:,0]<fusion.W)&(uv[:,1]>=0)&(uv[:,1]<fusion.H)
    xy=xy[good].astype(float); uv=uv[good].astype(float)
    info['tracked']=len(xy)
    if not len(xy) or np.linalg.norm(t)<1e-6:return out,info
    focal=fusion.K.diagonal()[:2]; center=fusion.K[:2,2]
    a=(xy-center)/focal; b=(uv-center)/focal
    ray0=np.column_stack((a,np.ones(len(a)))); ray1=np.column_stack((b,np.ones(len(b)))) @ R
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(ray0,ray1),axis=1),np.sum(ray0*ray1,axis=1)))
    support=angle>=1.
    info['pass_angle']=int(support.sum())
    if not np.any(support):return out,info
    a,b,xy,uv=a[support],b[support],xy[support],uv[support]
    hom=cv2.triangulatePoints(np.eye(3,4),T[:3,:],a.T,b.T).T
    valid=np.all(np.isfinite(hom),axis=1)&(np.abs(hom[:,3])>1e-9)
    pts=hom[valid,:3]/hom[valid,3:4]; xy=xy[valid];uv=uv[valid]
    prevpts=pts @ R.T+t
    ok=(pts[:,2]>.5)&(pts[:,2]<49.9)&(prevpts[:,2]>.5)
    pts,prevpts,xy,uv=pts[ok],prevpts[ok],xy[ok],uv[ok]
    err0=np.linalg.norm(pts[:,:2]/pts[:,2:3]*focal+center-xy,axis=1)
    err1=np.linalg.norm(prevpts[:,:2]/prevpts[:,2:3]*focal+center-uv,axis=1)
    ok=(err0<=1.5)&(err1<=1.5)
    info['triangulated']=int(ok.sum())
    return rasterize(xy[ok],pts[ok,2]),info

def longer_pair(folder,record,motion):
    tc=record['camera_stamp_ns']
    receipt=record['source']['camera']['receipt_ns']
    camera_in_lidar=np.linalg.inv(fusion.T)
    position=(motion.pose(tc) @ camera_in_lidar)[:3,3]
    eligible=[]
    for ref in rec.near(record['session'],rec.CAM,tc,650_000_000):
        stamp=ref['stamp_ns']
        if not tc-650_000_000<=stamp<=tc-200_000_000 or ref['receipt_ns']>receipt:
            continue
        try:
            prev_position=(motion.pose(stamp) @ camera_in_lidar)[:3,3]
        except rec.PoseSupportError:
            continue
        eligible.append((np.linalg.norm(prev_position-position),stamp,ref))
    if not eligible:
        return np.zeros((HEIGHT,WIDTH),np.float32),dict(available=False,tracked=0,pass_angle=0,triangulated=0,reason='no available past keyframe')
    ref=max(eligible,key=lambda x:(x[0],x[1]))[-1]
    image,_=rec.fetch(ref,rec.RosImage,rec.CAM)
    gray=cv2.cvtColor(rec.decode_rgb(image),cv2.COLOR_RGB2GRAY)
    depths,info=image_depth(folder,record,motion,ref,gray)
    info.update(previous_header=ref['stamp_ns'],previous_receipt=ref['receipt_ns'])
    return depths,info

def error_summary(parts,den):
    e=np.concatenate(parts) if parts else np.empty(0)
    return {'count':len(e),'fraction_of_hidden':len(e)/den if den else None,
            'mae_m':float(e.mean(dtype=np.float64)) if len(e) else None,
            'median_m':float(np.median(e)) if len(e) else None,
            'p90_m':float(np.percentile(e,90)) if len(e) else None,
            'over_1m_fraction':float(np.mean(e>1)) if len(e) else None}

def class_crossing(raster,estimate,labels):
    measured=raster[1:-1,:,0].astype(np.float32)
    possible=(measured>0)&(measured*50<49.9)
    padded=np.pad(possible,3)
    label_pad=np.pad(labels[1:-1],3,constant_values=255)
    y,x=np.nonzero(estimate[1:-1]>0)
    needed=np.ones(len(y),bool); donor=np.full(len(y),255,np.uint8)
    offsets=sorted((v*v+u*u,v,u) for v in range(-3,4) for u in range(-3,4) if 0<v*v+u*u<=9)
    for _,v,u in offsets:
        take=needed&padded[y+v+3,x+u+3]
        donor[take]=label_pad[y[take]+v+3,x[take]+u+3]
        needed[take]=False
    assert not np.any(needed)
    target=labels[y+1,x]
    good=(target<4)&(donor<4)
    return np.bincount(4*target[good]+donor[good],minlength=16).reshape(4,4)

def main():
    rows=sampled_rows()
    working=(DS/json.loads((DS/'training_protocol.json').read_bytes())['data']['working_cache_root']).resolve()
    yy,xx=np.indices((HEIGHT,WIDTH))
    data=[]; errors=collections.defaultdict(list); hidden_all=hidden_hist=0
    donors=np.zeros((4,4),np.int64); pictures=[]
    for i,row in enumerate(rows):
        folder=fusion.OUT/row['frame_dir']; record=json.loads((folder/'record.json').read_bytes())
        raster=np.load(DS/'training80/lidar_raster'/(row['sample_id']+'.npy'),allow_pickle=False)
        known=raster[:,:,0]>0; truth=raster[:,:,0].astype(np.float32)*50.
        held=(((xx//4)+2*((yy-1)//4)+i)%4)==0
        target=held&known&(truth<49.9); denom=int(target.sum());hidden_all+=denom
        visible=raster.copy();visible[held]=0
        local=local_depth(visible,RULES).astype(np.float32)*50.
        full=np.load(PIX/'estimated_depth'/(row['sample_id']+'.npy'),allow_pickle=False).astype(np.float32)*50.
        assert np.array_equal(full,local_depth(raster,RULES).astype(np.float32)*50)
        hist=np.zeros((HEIGHT,WIDTH),np.float32);uncomp=hist.copy();camera=hist.copy();cam_long=hist.copy();agree=hist.copy()
        used=[];issues={};cam={'available':False,'tracked':0,'pass_angle':0,'triangulated':0}
        long_info=dict(cam)
        now=record['camera_stamp_ns']; receipt=record['source']['camera']['receipt_ns']
        navlag=None
        try:
            nav,proof=navigation(folder/'navigation.npz',now,receipt)
            motion=PastMotion(nav,now)
            assert proof['imu_max_corrected']<=now and proof['gnss_max_header']<=now
            assert proof['imu_max_receipt']<=receipt and proof['gnss_max_receipt']<=receipt
            navlag=(now-motion.knot)/1e6
            hist,uncomp,agree,used,issues=historical(record,motion)
            camera,cam=image_depth(folder,record,motion)
            cam_long,long_info=longer_pair(folder,record,motion)
        except rec.PoseSupportError as e:
            issues['navigation']=str(e)
        hybrid=np.where(local>0,local,agree)
        views={'local':local,'history':hist,'uncompensated':uncomp,'camera':camera,
               'corroborated':agree,'hybrid':hybrid,'long_camera':cam_long}
        for name,values in views.items():
            pick=target&(values>0)
            errors[name].append(np.abs(values[pick]-truth[pick]))
        for name,values in [('camera',camera),('long_camera',cam_long)]:
            pick=known&(truth<49.9)&(values>0)
            errors['allmeasured_'+name].append(np.abs(values[pick]-truth[pick]))
        pick=target&(local==0)&(agree>0)
        errors['extra_after_local'].append(np.abs(agree[pick]-truth[pick]))
        if used:
            hidden_hist+=denom
            for name in ('local','history'):
                v=views[name];m=target&(v>0)
                errors['has_history_'+name].append(np.abs(v[m]-truth[m]))
            both=target&(local>0)&(hist>0)
            for name in ('local','history'):
                errors['shared_'+name].append(np.abs(views[name][both]-truth[both]))
            same=target&(uncomp>0)&(hist>0)
            for name in ('history','uncompensated'):
                errors['motion_shared_'+name].append(np.abs(views[name][same]-truth[same]))
            triple=target&(agree>0)&(local>0)
            for name in ('local','history','corroborated'):
                errors['consensus_shared_'+name].append(np.abs(views[name][triple]-truth[triple]))
            on_agreement=target&(agree>0)
            errors['raw_on_corroborated_sites'].append(np.abs(hist[on_agreement]-truth[on_agreement]))
            pictures.append((now,row,hist.copy()))
        with np.load(working/row['cache_file'],allow_pickle=False) as f:
            labels=f['sem']
        donors+=class_crossing(raster,full,labels)
        m=known.sum()/(318*WIDTH)
        h=np.count_nonzero((hist>0)&~known)/(318*WIDTH)
        new=np.count_nonzero((hist>0)&~known&(full==0))/(318*WIDTH)
        agreed_share=np.count_nonzero((agree>0)&~known)/(318*WIDTH)
        extra_agreed_share=np.count_nonzero((agree>0)&~known&(full==0))/(318*WIDTH)
        f=np.count_nonzero(full)/(318*WIDTH)
        data.append({'id':row['sample_id'],'session':row['session'],'target_ns':now,'receipt_ns':receipt,
                     'archive_current_scan_header_ns':record['lidar_stamp_ns'],'current_scan_received_ms_after_image_receipt':(record['source']['lidar']['receipt_ns']-receipt)/1e6,
                     'issue':issues,'navigation_lag_ms':navlag,'sweeps':used,'camera':cam,'long_camera':long_info,
                     'current_source_shard':Path(record['source']['lidar']['db']).name,
                     'hidden':denom,'n_reference':int(np.count_nonzero(known&(truth<49.9))),
                     'measured_fraction':m,'history_added_fraction':h,'local_added_fraction':f,'extra_beyond_local':new,
                     'corroborated_added_fraction':agreed_share,'corroborated_beyond_local':extra_agreed_share})
        print(i+1,row['sample_id'],'scans',len(used),'tracked',cam['tracked'],'triangulated',cam['triangulated'],flush=True)
    assert len(data)==26 and sum(map(len,errors['shared_history']))==sum(map(len,errors['shared_local']))
    valid=[v for v in data if v['sweeps']]
    med=lambda values:float(np.median(list(values)))
    all_reference=sum(x['n_reference'] for x in data)
    totals={}
    for k,arr in errors.items():
        denominator=hidden_hist if k.startswith('has_history_') or 'shared_' in k else hidden_all
        if k.startswith('allmeasured_'):denominator=all_reference
        totals[k]=error_summary(arr,denominator)
        if k.startswith('allmeasured_'):
            totals[k]['fraction_of_all_reference']=totals[k].pop('fraction_of_hidden')
    def summarize_camera(key):
        cams=[v[key] for v in data if v[key]['available']]
        return {'pairs':len(cams),'dt_median_ms':med(v['dt_ms'] for v in cams),
                'baseline_median_m':med(v['baseline_m'] for v in cams),
                'tracked':sum(v['tracked'] for v in cams),'pass_angle':sum(v['pass_angle'] for v in cams),
                'triangulated':sum(v['triangulated'] for v in cams)}
    cover=('measured_fraction','local_added_fraction','history_added_fraction','extra_beyond_local',
           'corroborated_added_fraction','corroborated_beyond_local')
    summary={'area':'southern validation only','scope':'Offline current archived depths are the reference. Additional previous scans, camera pairs and motion inputs respect current image receipt. No network was fitted.',
             'sample':'up to 4 evenly time-spaced frames in each of the 8 southern recordings; 26 frames',
             'rules':{'max_past_scans':MAX_SWEEPS,'window_ms':WINDOW_NS/1e6,'hidden_pattern':'4x4 blocked pixel holdout under 49.9 m, rotating modulo 4','camera_min_parallax_degrees':1,'max_reprojection_native_px':1.5,'same_working_image':[416,318],
                      'corroborated':'at least two distinct history scans at the same working pixel and a depth spread <=0.5 m, keeping the newest measurement; static-world project, no semantic labels',
                      'hybrid':'local first, then corroborated-only where no local depth was possible','long_camera':'max metric displacement among received RGB frames 200--650 ms in the past; same LK and triangulation thresholds as immediate previous frame'},
             'frames':len(data),'history_available_frames':len(valid),'hidden_total':hidden_all,'hidden_on_history_frames':hidden_hist,
             'sweep_counts':dict(collections.Counter(len(v['sweeps']) for v in data)),'errors':totals,
             'median_coverage_all':{k:med(v[k] for v in data) for k in cover},
             'median_coverage_on_history_frames':{k:med(v[k] for v in valid) for k in cover},
             'labelled_target_donor_pairs':donors.tolist(),
             'camera':summarize_camera('camera'),'long_camera':summarize_camera('long_camera'),
             'records':data}
    example=sorted(pictures,key=lambda v:v[0])[len(pictures)//2]
    _,row,history=example
    with np.load(working/row['cache_file'],allow_pickle=False) as f: rgb=f['rgb']
    current=np.load(DS/'training80/lidar_raster'/(row['sample_id']+'.npy'),allow_pickle=False)[:,:,0].astype(np.float32)*50.
    fill=np.load(PIX/'estimated_depth'/(row['sample_id']+'.npy'),allow_pickle=False).astype(np.float32)*50.
    history[current>0]=0
    summary['example_id']=row['sample_id']
    plot_example(row['sample_id'],rgb[1:-1],current[1:-1],fill[1:-1],history[1:-1])
    tmp=OUT/'result.tmp.json'
    tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,OUT/'南区深度核验.json')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False),flush=True)

def plot_example(sid,rgb,current,fill,history):
    import subprocess
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC:lang=zh-cn'],text=True).strip()
    plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(2,2,figsize=(9.6,7.45))
    fig.subplots_adjust(left=.025,right=.90,bottom=.10,top=.95,wspace=.03,hspace=.16)
    axes[0,0].imshow(rgb,interpolation='nearest')
    axes[0,0].set_title('当前相机画面')
    palette=plt.get_cmap('viridis').copy();palette.set_bad('#152530')
    for ax,a,name in zip(axes.flat[1:],(current,fill,history),('当前雷达实测','单帧邻域估计，新增位置','历史扫描对齐后，新增位置')):
        plot=ax.imshow(np.ma.masked_less_equal(a,0),vmin=0,vmax=35,cmap=palette,interpolation='nearest')
        ax.set_title(f'{name}（{100*np.mean(a>0):.1f}%）')
    for ax in axes.flat:ax.axis('off')
    cb=fig.colorbar(plot,cax=fig.add_axes([.926,.29,.018,.46]),ticks=[0,10,20,30,35],extend='max')
    cb.ax.set_title('米',fontsize=10)
    fig.text(.026,.050,'下排仅显示当前没有实测回波的像素。各深度图共用色标，深色表示该层无值。',fontsize=10)
    fig.text(.026,.015,'南区实录　'+sid.replace('_',' '),fontsize=9,color='#455660')
    fig.savefig(OUT/'南区单帧与历史点云.png',dpi=145,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    main()
