"""Current-return geometry before rasterization; no semantic inputs."""
import sys
import cv2
import numpy as np
from scipy.spatial import cKDTree
from paths import DS,H,W
sys.path.insert(0,str(DS/"vehicle_surface_probe"))
import terrain
sys.path.insert(0,str(DS/"pixel_early_fusion80"))
from depth_layers import local_depth

COLUMNS = ("camera_depth","vehicle_z","reflectivity","measured","left_range_change","right_range_change",
    "left_height_change","right_height_change","left_reflectivity_change","right_reflectivity_change",
    "left_valid","right_valid","left_break","right_break","height_above_ground","ground_valid",
    "mean_height_above_ground","sd_height_above_ground","height_statistics_valid","plane_roughness","plane_valid",
    "mean_reflectivity","sd_reflectivity","neighbor_support","deskew_valid",
    "local_depth","local_valid","local_support","history_depth","history_valid","history_support","history_age")
I={name:i for i,name in enumerate(COLUMNS)}
def light(x):
    return np.clip(np.log1p(np.maximum(x,0))/np.log(257.),0,1)
def limit(r):
    return np.maximum(.5,.04*r)
def work_xy(uv):
    xy=np.floor((uv.astype(np.float64)+.5)*[W/1624,(H-2)/1240]).astype(np.int32)
    xy[:,1]+=1
    return xy
def scan_line(raw,source,vehicle,ranges,refl,uv,arch_delta,arch_valid):
    finite=np.isfinite(raw["x"])&np.isfinite(raw["y"])&np.isfinite(raw["z"])&np.isfinite(raw["intensity"])
    rid=np.flatnonzero(finite)
    sc=raw["scan_id"][rid];ix=raw["scan_idx"][rid].astype(np.int64); echo=raw["is_2nd_return"][rid]
    order=np.lexsort((rid,ix,echo,sc));rid=rid[order];sc=sc[order];ix=ix[order];echo=echo[order]
    same=(sc[1:]==sc[:-1])&(echo[1:]==echo[:-1])
    duplicate=same&(ix[1:]==ix[:-1]);amb=np.zeros(len(rid),bool)
    amb[:-1]|=duplicate;amb[1:]|=duplicate
    lookup=np.full(len(raw),-1,np.int32);lookup[source]=np.arange(len(source))
    vis=lookup[rid]
    ok=same&((ix[1:]-ix[:-1])==1)&~amb[:-1]&~amb[1:]&(vis[1:]>=0)&(vis[:-1]>=0)
    a,b=vis[:-1][ok],vis[1:][ok]
    assert np.all(arch_valid[a,1]) and np.all(arch_valid[b,0])
    d=ranges[b]-ranges[a];np.testing.assert_allclose(d,arch_delta[a,1,0],atol=2e-4,rtol=1e-5)
    dz=vehicle[b,2]-vehicle[a,2]
    jump=np.abs(d)>limit(np.minimum(ranges[b],ranges[a]))
    tab=np.zeros((len(source),10),np.float32)
    for side,ids in ((0,b),(1,a)):
        tab[ids,side]=np.clip(d/3,-1,1);tab[ids,2+side]=np.clip(dz/2,-1,1)
        tab[ids,4+side]=light(refl[b])-light(refl[a]);tab[ids,6+side]=1;tab[ids,8+side]=jump
    mid=work_xy((uv[a[jump]]+uv[b[jump]])*.5)
    gate=np.zeros((H,W),np.uint8)
    valid=(mid[:,0]>=0)&(mid[:,0]<W)&(mid[:,1]>0)&(mid[:,1]<H-1)
    gate[mid[valid,1],mid[valid,0]]=1
    return tab,gate,raw["scan_id"][source]

def neighbors(xyz,refl,slant,uv,pick,scan,channel,barrier):
    vehicle=xyz.astype(np.float64)@terrain.ROT.T+terrain.ORIGIN
    feats=terrain.features_from_points(xyz,refl,slant,np.arange(len(xyz)))
    hag=feats[:,7];ground_valid=feats[:,11].astype(bool)
    channel[:,I["height_above_ground"]]=np.where(ground_valid[pick],np.clip(hag[pick]/4,-1,1),0)
    channel[:,I["ground_valid"]]=ground_valid[pick]
    tree=cKDTree(vehicle)
    for start in range(0,len(pick),2048):
        ids=pick[start:start+2048];dst=channel[start:start+len(ids)]
        dd,nn=tree.query(vehicle[ids],k=32,distance_upper_bound=1.0)
        good=np.isfinite(dd);nn=np.minimum(nn,len(xyz)-1)
        good &= np.abs(slant[nn]-slant[ids,None])<=limit(np.minimum(slant[nn],slant[ids,None]))
        # A beam break between projected positions blocks the local neighborhood across that surface.
        for part in (.25,.5,.75):
            pos=uv[ids,None,:]+part*(uv[nn]-uv[ids,None,:])
            xy=work_xy(pos.reshape(-1,2)).reshape(*nn.shape,2)
            good &= (barrier[np.clip(xy[:,:,1],0,H-1),np.clip(xy[:,:,0],0,W-1)]==0)|(nn==ids[:,None])
        n=good.sum(1);div=np.maximum(n,1)
        dst[:,I["neighbor_support"]]=np.log1p(n)/np.log(33.)
        ref=refl[nn].astype(np.float64)
        mu=(ref*good).sum(1)/div;var=((ref-mu[:,None])**2*good).sum(1)/div
        dst[:,I["mean_reflectivity"]]=light(mu);dst[:,I["sd_reflectivity"]]=light(np.sqrt(var))
        valid=good&ground_valid[nn];nh=valid.sum(1)
        value=hag[nn].astype(np.float64);mh=(value*valid).sum(1)/np.maximum(nh,1)
        sd=np.sqrt(((value-mh[:,None])**2*valid).sum(1)/np.maximum(nh,1))
        multi=np.any(valid & (scan[nn]!=scan[ids,None]),axis=1)
        h_ok=(nh>=3)&multi
        dst[:,I["mean_height_above_ground"]]=np.where(h_ok,np.clip(mh/4,-1,1),0)
        dst[:,I["sd_height_above_ground"]]=np.where(h_ok,np.minimum(sd/2,1),0)
        dst[:,I["height_statistics_valid"]]=h_ok
        delta=vehicle[nn]-vehicle[ids,None,:]
        # Centering every patch keeps covariance stable even for far measurements.
        moments=terrain.moments(*delta.transpose(2,0,1))
        _,_,_,rough,ok,_,_=terrain.plane_from_moments([n]+[(s*good).sum(1) for s in moments[1:]],min_n=12)
        ok &= np.any(good & (scan[nn]!=scan[ids,None]),axis=1)
        dst[:,I["plane_roughness"]]=np.where(ok,np.clip(rough,0,1),0)
        dst[:,I["plane_valid"]]=ok

def current(directory,rec):
    with np.load(directory/"fusion.npz",allow_pickle=False) as f:
        source,uv,xyz,z,refl,ranges=[f[k] for k in terrain.SOURCE_KEYS]
        delta,valid=f["scan_delta"],f["scan_valid"]
    with np.load(directory/"raw_points.npz",allow_pickle=False) as f:raw=f["points"]
    assert len(source)==len(xyz)==rec["visible_points"] and np.all(np.diff(source.astype(np.int64))>0)
    flat,pick=terrain.choose_pixels(source,uv,z,xyz[:,2],refl)
    tab=np.zeros((len(flat),I["local_depth"]),np.float32)
    vehicle=xyz.astype(np.float64)@terrain.ROT.T+terrain.ORIGIN
    tab[:,0]=np.clip(z[pick]/50,0,1);tab[:,1]=np.clip(vehicle[pick,2]/5,-1,1)
    tab[:,2]=light(refl[pick]);tab[:,3]=1
    lines,barrier,scan=scan_line(raw,source,vehicle,ranges,refl,uv,delta,valid)
    tab[:,4:14]=lines[pick]
    neighbors(xyz,refl,ranges,uv,pick,scan,tab,barrier)
    tab[:,I["deskew_valid"]]=rec["motion_method"]!="static_R2"
    assert np.isfinite(tab).all()
    return flat,tab.astype(np.float16),barrier,source[pick]

def fill_near(flat,tab,barrier):
    work=np.zeros((H,W,3),np.float16); work.reshape(-1,3)[flat,0]=tab[:,0]
    # The frozen local-fill rule is also the eligibility rule of the historical cache.
    old={"valid_image_rows":[1,H-2],"completion":{"radius_pixels":3,"minimum_support":2,
         "maximum_depth_spread_m":.5,"upper_donor_depth_m":49.9}}
    donor=work[:,:,0].astype(np.float32)*50
    legacy=local_depth(work,old).astype(np.float32)*50
    yy,xx=np.mgrid[-3:4,-3:4];ring=((xx*xx+yy*yy<=9)&(xx*xx+yy*yy>0)).astype(np.uint8)
    n=cv2.filter2D(((donor>0)&(donor<=10)).astype(np.float32),-1,ring.astype(np.float32),borderType=cv2.BORDER_CONSTANT)
    high=cv2.dilate(donor,ring,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    # Existing far or clipped-to-50 returns are occluders too.
    low=cv2.erode(np.where(donor>0,donor,1000.),ring,borderType=cv2.BORDER_CONSTANT,borderValue=1000)
    stop=cv2.dilate(barrier,np.ones((3,3),np.uint8))>0
    eligible=(legacy>0)&(legacy<=10)&(n>=2)&(high<=10)&(high-low<=.5)&~stop
    ids=np.flatnonzero(eligible)
    local=np.stack([legacy.ravel()[ids]/10,np.ones(len(ids)),np.minimum(n.ravel()[ids]/28,1)],axis=1).astype(np.float16)
    return ids.astype(np.int32),local,(donor==0)&(legacy==0),stop,high,low

