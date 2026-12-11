"""Executed vehicle footprint is the authoritative harvested history."""
import numpy as np
from . import planning_core as pc


class HarvestGrid(pc.PlanningGrid):
    native_layers = ('harvested',)        # the C++ lookup applies raw_effective/reg_valid below

    def __init__(self, bounds, cell=.25):
        super().__init__(bounds, cell)
        self.harvested = np.zeros(self.shape, bool)
        self.crop_seen = np.zeros(self.shape, bool)
        # crop only because a camera 'harvested' label on ground the vehicle has not cut was not believed (apply_delta)
        self.crop_assumed = np.zeros(self.shape, bool)
        self.unswept_harvested_is_crop = False        # planning.map.visual_harvested 'crop'
        self.changed = set()
        self.geometry_id = ''

    def raw_effective(self, iy, ix):
        c = super().raw_effective(iy, ix)
        # Obstacles always win, including obstacles observed after the vehicle passed.
        c[self.harvested[iy, ix] & (c != pc.BLOCKED)] = pc.HARVESTED
        return c

    def reg_valid(self, iy, ix):
        # On executed ground only a regularized obstacle may override the passage history.
        return (super().reg_valid(iy, ix)
                & (~self.harvested[iy, ix] | (self.reg[iy, ix] == pc.BLOCKED)))

    def apply_delta(self, rows, avail_s, ground_z=None, tall_m=1.4):
        """Operator rule 2026-11-10 (planning.map.visual_harvested 'crop'): ground this vehicle has not cut or driven
        is not harvested on the camera's word. In the field the camera labelled standing rice harvested, which ended
        rows at the label and left that crop out of the field. Such a label is stored as rice and noted in
        crop_assumed: weaker evidence than a rice label, the mission counts it as field only inside its own pass."""
        if not self.unswept_harvested_is_crop:
            return super().apply_delta(rows, avail_s, ground_z, tall_m)
        a = rows[rows['layer'] == 1]
        ix = a['kx'].astype(np.int64) - self.k0[0]
        iy = a['ky'].astype(np.int64) - self.k0[1]
        ok = (ix >= 0) & (iy >= 0) & (ix < self.shape[1]) & (iy < self.shape[0])
        claimed = ok & (a['semantic'] == pc.HARVESTED)
        claimed[claimed] = ~self.harvested[iy[claimed], ix[claimed]]
        rice = ok & (a['semantic'] == pc.RICE)
        a['semantic'][claimed] = pc.RICE
        n = super().apply_delta(a, avail_s, ground_z, tall_m)
        self.crop_assumed[iy[rice], ix[rice]] = False
        self.crop_assumed[iy[claimed], ix[claimed]] = True
        return n

    def harvest(self, points, t, *, cutter=False, forward=True):
        # Passage updates the operator's coverage map. Only measured forward blade travel
        # supplies independent cutting evidence for a later reverse.
        ix, iy, ok = self.index(points[:, 0], points[:, 1])
        ix, iy = ix[ok], iy[ok]
        allowed = self.cls[iy, ix] != pc.BLOCKED
        ix, iy = ix[allowed], iy[allowed]
        fresh = ~self.harvested[iy, ix]
        self.note_harvest(iy[fresh],ix[fresh])
        self.harvested[iy, ix] = True
        if cutter:
            self.t_sweep[iy, ix] = t
        elif forward:
            # Only actual forward passage may support a later same-swath return.
            self.t_trav[iy, ix] = t
        self._recolor(iy, ix)

    def note_harvest(self, iy, ix):
        self.changed.update((iy*self.shape[1]+ix).tolist())

    def overview(self, outline=None):
        return self

    def local_observation(self, pose, radius=10.):
        """Newest real classified observation near the machine, excluding carved and never-observed cells."""
        x,y=np.floor(np.asarray(pose[:2])/self.cell).astype(int)-self.k0
        n=int(np.ceil(radius/self.cell))
        x0,x1=max(0,x-n),min(self.shape[1],x+n+1)
        y0,y1=max(0,y-n),min(self.shape[0],y+n+1)
        if x0>=x1 or y0>=y1:return None
        sl=np.s_[y0:y1,x0:x1]
        yy,xx=np.ogrid[y0:y1,x0:x1]
        known=(self.cls[sl]<=pc.BLOCKED) & ~self.stale[sl] & ((xx-x)**2+(yy-y)**2<=n*n)
        stamps=getattr(self, 'safety_observed_s', self.t_obs)[sl][known]
        return float(stamps.max()) if stamps.size and stamps.max()>-1e8 else None

    def corridor_observation(self, pose, plan, radius):
        """Require observed ground along the next three metres of the current travel segment."""
        path=plan.get('path') or []
        index=(plan.get('maneuver') or {}).get('seg',0)
        if plan.get('stop') or not 0<=index<len(path):return None
        xy=np.asarray(path[index]['xy'],float)
        if len(xy)<2:return None
        nearest=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        ahead=xy[nearest:]
        if len(ahead)<2:return None
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ahead,axis=0),axis=1))]
        length=min(3.,arc[-1])
        if length<=0.:return None
        samples=np.array([np.interp([length/2,length],arc,ahead[:,axis]) for axis in (0,1)]).T
        stamps=[self.local_observation(point,radius) for point in samples]
        return min(stamps) if None not in stamps else None

    def remember_crop(self):
        self.crop_seen |= (self.cls == pc.RICE) & ~self.crop_assumed

    def snapshot(self, frame):
        return dict(harvested=self.harvested.copy(), crop_seen=self.crop_seen.copy(),
                    crop_assumed=self.crop_assumed.copy(),
                    k0=self.k0.copy(), cell=self.cell, frame=frame, geometry_id=self.geometry_id)

    def restore(self, data, frame):
        if (str(data['geometry_id']) != self.geometry_id or str(data['frame']) != frame or data['harvested'].shape != self.shape or
                not np.array_equal(data['k0'], self.k0) or float(data['cell']) != self.cell):
            raise ValueError('harvest history frame/grid mismatch')
        self.harvested[:] = data['harvested']
        self.crop_seen[:] = data['crop_seen']
        if 'crop_assumed' in data:
            self.crop_assumed[:] = data['crop_assumed']
        self.changed.update(np.flatnonzero(self.harvested).tolist())
        self.refresh()
