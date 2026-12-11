"""Causal previous-to-future geometry from recorded sweep and navigation receipts."""
import functools
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RELEASE = ROOT.parents[4] / 'field_boundary_fusion_R2_20261127'
sys.path.insert(0, str(RELEASE / 'tools'))
import fusion
import recordings as rec

HORIZON_NS = 100_000_000
MAX_SWEEP_AGE = 250_000_000
WIDTH, HEIGHT = 416, 320


def navigation(path, stamp, receipt):
    with np.load(path, allow_pickle=False) as z:
        shift = round(fusion.CFG['imu_clock_shift_s'] * 1e9)
        imu, ir = z['imu_stamp_ns'], z['imu_receipt_ns']
        keep = (imu <= stamp) & (imu + shift <= stamp) & (ir <= receipt)
        gnss, gr = z['gnss_stamp_ns'], z['gnss_receipt_ns']
        use = (gnss <= stamp) & (gr <= receipt)
        fields = z['gnss_fields'].tolist()
        rows = [dict(stamp_ns=int(t), **dict(zip(fields, v)))
                for t, v in zip(gnss[use], z['gnss_values'][use])]
        for row in rows:
            row['heading_deg'] = (row['heading_deg'] - fusion.CFG.get('gnss_heading_offset_deg', 0.)) % 360.
        nav = rec.PoseTimeline(imu[keep], z['imu_quat_xyzw'][keep], rows, fusion.CFG)
        audit = {name: int(a.max()) for name, a in (
            ('imu_max_header', imu[keep]), ('imu_max_corrected', imu[keep]+shift),
            ('imu_max_receipt', ir[keep]), ('gnss_max_header', gnss[use]), ('gnss_max_receipt', gr[use]))}
    return nav, audit


class PastMotion:
    def __init__(self, nav, previous):
        self.nav = nav
        self.knot = int(min(nav.nt[-1], nav.it[-1], previous))
        start = self.knot - 200_000_000
        if previous-self.knot > round(fusion.CFG['gnss_gap_limit_s'] * 1e9):
            raise rec.PoseSupportError('stale pose at previous frame')
        nav.poses(np.arange(start, self.knot+1, 1_000_000, dtype=np.int64))
        initial, final = rec.pose(nav, start), rec.pose(nav, self.knot)
        self.origin = final[:3, 3]
        self.rotation = Rotation.from_matrix(final[:3, :3])
        self.v = (self.origin-initial[:3, 3])/.2
        self.omega = (Rotation.from_matrix(initial[:3, :3]).inv()*self.rotation).as_rotvec()/.2

    def poses(self, stamps):
        stamps = np.asarray(stamps, dtype=np.int64)
        known = stamps <= self.knot
        origin = np.empty((len(stamps), 3))
        quat = np.empty((len(stamps), 4))
        if known.any():
            ant, rot = self.nav.poses(stamps[known])
            origin[known] = ant + rot.apply(self.nav.pIL-self.nav.pIA)
            quat[known] = (rot*self.nav.RIL).as_quat()
        if (~known).any():
            dt = (stamps[~known]-self.knot)[:, None] / 1e9
            origin[~known] = self.origin + dt*self.v
            quat[~known] = (self.rotation*Rotation.from_rotvec(dt*self.omega)).as_quat()
        return origin, Rotation.from_quat(quat)

    def pose(self, stamp):
        xyz, rot = self.poses([stamp])
        return fusion.rigid(xyz[0], rot.as_matrix()[0])


@functools.lru_cache(maxsize=1)
def october_sessions():
    records = json.loads((fusion.OLD / 'source_associations.json').read_text())['records']
    return {r['source_session']: (r['source_bag'], r['source_timestamp_index']) for r in records}


@functools.lru_cache(maxsize=3)
def indexed_clouds(session):
    base, filename = october_sessions()[session]
    with np.load(filename, allow_pickle=False) as z:
        h,r,i,f = [z['iv_points_'+key] for key in ('header','recorder','id','file')]
    order = np.argsort(h, kind='stable')
    return Path(base), h[order], r[order], i[order], f[order]


def earlier_refs(session, p, received):
    if session in october_sessions():
        base,h,r,ids,files = indexed_clouds(session)
        lo,hi = np.searchsorted(h, [p-MAX_SWEEP_AGE, p+1])
        return sorted([dict(db=str(base/f'rosbag2_{files[i]}.db3'), id=int(ids[i]),
                            receipt_ns=int(r[i]),stamp_ns=int(h[i]))
                       for i in range(lo,hi) if received-350_000_000 <= r[i] <= received],
                      key=lambda x:(x['stamp_ns'],x['receipt_ns'],x['id']),reverse=True)
    refs = []
    for begin,end,path,topics in rec.session_index(session):
        if end < received-350_000_000 or begin > received or rec.LID not in topics:
            continue
        with rec.readonly(path) as db:
            query = ('select id,timestamp,substr(data,1,12) from messages '
                     'where topic_id=? and timestamp between ? and ?')
            for mid,r,header in db.execute(query,(topics[rec.LID], received-350_000_000, received)):
                sec,nsec = struct.unpack_from('<iI',header,4)
                h = sec*10**9+nsec
                if p-MAX_SWEEP_AGE <= h <= p:
                    refs.append(dict(db=str(path),id=mid,receipt_ns=r,stamp_ns=h))
    return sorted(refs,key=lambda x:(x['stamp_ns'],x['receipt_ns'],x['id']),reverse=True)


def past_returns(session, p, receipt):
    for ref in earlier_refs(session,p,receipt):
        scan,_ = rec.fetch(ref,rec.PointCloud2,rec.LID)
        raw = rec.raw_cloud(scan)
        data = np.column_stack([raw[n] for n in ('x','y','z','intensity')])
        ids,_ = rec.color._scan_indices(data, raw['timestamp'])
        times = np.rint(raw['timestamp'][ids]*1e9).astype(np.int64)
        keep = (times <= p) & (times >= p-300_000_000)
        if keep.any():
            return data[ids[keep],:3], times[keep], ref
    return None


def project_correspondences(xyz, times, motion, previous):
    origins, rot = motion.poses(times)
    world = origins + rot.apply(xyz)
    def project_at(stamp):
        T = motion.pose(stamp)
        ids,uv,_,z = fusion.project((world-T[:3,3]) @ T[:3,:3])
        return ids, (uv+.5)*np.array([416/1624,318/1240])-.5+[0.,1.], z
    ids0,old,_ = project_at(previous)
    ids1,new,depth = project_at(previous+HORIZON_NS)
    _,a,b = np.intersect1d(ids0,ids1,assume_unique=True,return_indices=True)
    xy = np.floor(new[b]+.5).astype(np.int64)
    inside = (xy[:,0]>=0)&(xy[:,0]<416)&(xy[:,1]>=1)&(xy[:,1]<=318)
    xy,delta,z = xy[inside],(old[a]-new[b])[inside],depth[b][inside]
    if not len(xy):
        return np.empty(0,np.int32), np.empty((0,2),np.float16)
    key = xy[:,1]*416 + xy[:,0]
    order = np.lexsort((np.arange(len(key)),z,key))
    select = order[np.r_[True,np.diff(key[order])!=0]]
    source = xy[select]+delta[select]
    visible = (source[:,0]>=0)&(source[:,0]<=415)&(source[:,1]>=1)&(source[:,1]<=318)
    select = select[visible]
    return key[select].astype(np.int32), delta[select].astype(np.float16)
