"""Causal two-sweep optical depth and optional checks against the previous raw camera image."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
DS = OUT.parent
sys.path.insert(0, str(DS / 'motion_semantic_prior80'))
from motion_geometry import PastMotion, fusion, indexed_clouds, navigation, october_sessions, rec

S = json.loads((OUT / 'protocol.json').read_bytes())
WINDOW = S['window_ms'] * 1_000_000
H, W = 320, 416
SCALE = np.array([W / fusion.W, 318 / fusion.H])
cv2.setNumThreads(1)


@lru_cache(maxsize=3)
def october_camera(session):
    base, name = october_sessions()[session]
    with np.load(name, allow_pickle=False) as z:
        h, r, ids, files = [z['camera_image_raw_' + k] for k in ('header','recorder','id','file')]
    order = np.argsort(h, kind='stable')
    return Path(base), h[order], r[order], ids[order], files[order]


def index_ref(index, i):
    base,h,r,ids,files = index
    return dict(db=str(base / f'rosbag2_{files[i]}.db3'), id=int(ids[i]),
                stamp_ns=int(h[i]), receipt_ns=int(r[i]))


def exact(index, stamp, shard, message):
    h = index[1]
    lo, hi = np.searchsorted(h, [stamp, stamp + 1])
    matches = [index_ref(index, i) for i in range(lo,hi)
               if int(index[3][i]) == message and f'rosbag2_{index[4][i]}.db3' == shard]
    if len(matches) != 1:
        raise ValueError(('ambiguous source in recording', stamp, shard, message, len(matches)))
    return matches[0]


def sources(record):
    src = record['source']
    previous = record['previous']
    session = record['session']
    if 'camera' in src:
        return src['camera'], src['lidar'], previous
    camera_index = october_camera(session)
    current = exact(camera_index, record['camera_stamp_ns'],src['camera_source_db'],src['camera_message_id'])
    lidar = exact(indexed_clouds(session),record['lidar_stamp_ns'],src['lidar_source_db'],src['lidar_message_id'])
    if previous:
        ref = exact(camera_index,previous['header_ns'],previous['source_db'],previous['message_id'])
        assert ref['receipt_ns'] == previous['recorder_ns']
        previous = ref
    return current, lidar, previous


def candidates(session, camera, current):
    tc = camera['stamp_ns']
    if session in october_sessions():
        idx = indexed_clouds(session)
        a,b = np.searchsorted(idx[1],[tc-WINDOW,min(tc,current['stamp_ns'])])
        refs = [index_ref(idx,i) for i in range(a,b)]
    else:
        refs = rec.near(session,rec.LID,tc,WINDOW)
    unique = {}
    for r in sorted(refs,key=lambda v:(v['stamp_ns'],v['receipt_ns'],v['id'])):
        if (tc-WINDOW <= r['stamp_ns'] < min(tc,current['stamp_ns'])
                and r['receipt_ns'] <= camera['receipt_ns']
                and (Path(r['db']).name,r['id']) != (Path(current['db']).name,current['id'])):
            unique.setdefault(r['stamp_ns'],r)
    return list(reversed(unique.values()))


@lru_cache(maxsize=12)
def scan_points(db, mid, received, stamp):
    ref = dict(db=db,id=mid,receipt_ns=received,stamp_ns=stamp)
    scan,_ = rec.fetch(ref,rec.PointCloud2,rec.LID)
    raw = rec.raw_cloud(scan)['timestamp']
    raw = raw[np.isfinite(raw) & (raw>0)]
    points,times,_,_ = rec.color.prepare_scan(scan)
    if len(raw)==0 or len(times)==0:
        return None
    return (points[:,:3].copy(),times,
            round(float(raw.min())*1e9),round(float(raw.max())*1e9))


def project_scan(points,times,motion,destination):
    # Several returns can have exactly the same firing time.
    times_unique,inv = np.unique(times,return_inverse=True)
    origins,rotations = motion.poses(times_unique)
    mats = rotations.as_matrix()[inv]
    world = origins[inv] + np.einsum('nij,nj->ni',mats,points)
    local = (world - destination[:3,3]) @ destination[:3,:3]
    ids,uv,_,z = fusion.project(local)
    xy = np.floor((uv+.5)*SCALE).astype(np.int32)
    xy[:,1] += 1
    valid = ((xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=1)&(xy[:,1]<=318)&(z>.5)&(z<49.9))
    idx,xy,z = ids[valid],xy[valid],z[valid]
    cell = xy[:,1]*W+xy[:,0]
    depth = np.zeros(H*W,np.float32)
    firing = np.zeros(H*W,np.int64)
    if cell.size:
        order = np.lexsort((idx,z,cell))
        pick = order[np.r_[True,np.diff(cell[order])!=0]]
        depth[cell[pick]] = z[pick]
        firing[cell[pick]] = times[idx[pick]]
    return depth,firing


def collect(record,camera,current,motion):
    dest = motion.pose(camera['stamp_ns'])
    tc = camera['stamp_ns']
    used,depth,firing = [],[],[]
    omitted = Counter()
    for ref in candidates(record['session'],camera,current):
        scan = scan_points(ref['db'],ref['id'],ref['receipt_ns'],ref['stamp_ns'])
        if scan is None:
            omitted['empty_scan'] += 1
            continue
        xyz,times,first,last = scan
        if first < tc-WINDOW or last >= tc or last > current['stamp_ns']:
            omitted['scan_outside_time_window'] += 1
            continue
        try:
            z,t = project_scan(xyz,times,motion,dest)
        except rec.PoseSupportError as e:
            omitted[str(e)] += 1
            continue
        depth.append(z)
        firing.append(t)
        used.append(dict(header_ns=ref['stamp_ns'],first_ns=first,last_ns=last,receipt_ns=ref['receipt_ns'],
                         message=ref['id'],shard=Path(ref['db']).name))
        if len(used)==S['max_scans']:
            break
    return used,depth,firing,dict(omitted)


def agreed(depth,firing,holes,tc):
    empty = ([],[],[],[],[])
    if len(depth)<S['min_support']:
        return tuple(np.array(v,dtype=d) for v,d in zip(empty,(np.int32,np.float32,np.uint8,np.uint8,np.uint32)))
    stack = np.stack(depth)
    obs = stack>0
    support = obs.sum(axis=0)
    low = np.min(np.where(obs,stack,np.inf),axis=0)
    cells = np.flatnonzero(holes & (support>=S['min_support']) & (stack.max(axis=0)-low<=S['max_spread_m']))
    slot = obs[:,cells].argmax(axis=0)
    z = stack[slot,cells]
    age = np.rint((tc-np.stack(firing)[slot,cells])/1000).astype(np.uint32)
    assert np.all((age>0)&(age<=WINDOW//1000))
    return cells.astype(np.int32),z,support[cells].astype(np.uint8),slot.astype(np.uint8),age


def tracking_image(ref):
    msg,_ = rec.fetch(ref,rec.RosImage,rec.CAM)
    gray = cv2.cvtColor(rec.decode_rgb(msg),cv2.COLOR_RGB2GRAY)
    assert gray.shape == (fusion.H,fusion.W)
    return cv2.resize(gray,(W,318),interpolation=cv2.INTER_AREA)


def image_check(cells,z,camera,previous,motion):
    # 0 = abstain, 1 = consistent, 2 = confident track contradicts the rigid projection.
    flags = np.zeros(len(cells),np.uint8)
    meta = dict(available=False)
    if not len(cells):
        return flags,meta
    if not previous or previous['stamp_ns']>=camera['stamp_ns'] or previous['receipt_ns']>camera['receipt_ns']:
        return flags,dict(available=False,reason='no prior image received on time')
    assert Path(previous['db']).parent == Path(camera['db']).parent
    try:
        transform = fusion.T @ np.linalg.solve(motion.pose(previous['stamp_ns']),motion.pose(camera['stamp_ns'])) @ np.linalg.inv(fusion.T)
    except rec.PoseSupportError as e:
        return flags,dict(available=False,reason=str(e))
    xy = np.column_stack((cells%W,cells//W-1)).astype(np.float32)
    native = (xy+.5)/SCALE-.5
    xyz = np.column_stack(((native-fusion.K[:2,2])/fusion.K.diagonal()[:2],np.ones(len(z))))*z[:,None]
    prev_xyz = xyz @ transform[:3,:3].T + transform[:3,3]
    expected = ((prev_xyz[:,:2]/np.maximum(prev_xyz[:,2:3],1e-5))*fusion.K.diagonal()[:2]+fusion.K[:2,2]+.5)*SCALE-.5
    visible = np.flatnonzero((prev_xyz[:,2]>.5)&(expected[:,0]>=4)&(expected[:,0]<W-4)&
                             (expected[:,1]>=4)&(expected[:,1]<318-4)&(xy[:,0]>=4)&(xy[:,0]<W-4)&
                             (xy[:,1]>=4)&(xy[:,1]<318-4))
    meta = dict(available=True,previous_header_ns=previous['stamp_ns'],previous_receipt_ns=previous['receipt_ns'],
                previous_shard=Path(previous['db']).name,previous_message=previous['id'],in_view=int(len(visible)))
    if len(visible):
        now,prior = tracking_image(camera),tracking_image(previous)
        x = xy[visible].reshape(-1,1,2)
        lk = dict(winSize=(15,15),maxLevel=2,minEigThreshold=1e-4,
                  criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
        f,ok,err = cv2.calcOpticalFlowPyrLK(now,prior,x,None,**lk)
        b,ok2,_ = cv2.calcOpticalFlowPyrLK(prior,now,f,None,**lk)
        uv = f[:,0]
        trusted = ((ok[:,0]!=0)&(ok2[:,0]!=0)&(err[:,0]<=20)&
                   (np.linalg.norm(b[:,0]-x[:,0],axis=1)<=1)&(uv[:,0]>=4)&(uv[:,0]<W-4)&
                   (uv[:,1]>=4)&(uv[:,1]<318-4))
        residual = np.linalg.norm(uv-expected[visible],axis=1)
        flags[visible[trusted]] = np.where(residual[trusted]<=2.0,1,2)
    return flags,meta
