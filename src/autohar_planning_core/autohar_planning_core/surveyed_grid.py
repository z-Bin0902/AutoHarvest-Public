"""Surveyed crop prior and executed coverage, with an independent live safety overlay."""
from collections import deque

import numpy as np

from . import planning_core as pc
from .field_outline import rasterize
from .harvest_grid import HarvestGrid


class SurveyedGrid(HarvestGrid):
    """A bounded field raster. Perception can block motion, never change crop progress."""
    requires_active_harvest = True

    def __init__(self, ring, survey_id, geometry_id='', cell=.25):
        ring = np.asarray(ring, float)
        # Match the existing local planner's 60 m boundary query and 48 m regularization window.
        low, high = ring.min(axis=0)-64., ring.max(axis=0)+64.
        size = np.ceil(high/cell)-np.floor(low/cell)+1
        if np.prod(size) > 2_000_000:
            raise ValueError('surveyed field raster exceeds 2 million cells; split the field')
        super().__init__([*low, *high], cell)
        self.survey_id = str(survey_id)
        self.geometry_id = geometry_id
        self.ring = ring.copy()
        self.domain = rasterize(ring, self)
        self.crop_seen[:] = self.domain
        self.safety_observed_s = np.full(self.shape, -1e9, np.float32)
        self.obstacles = np.zeros(self.shape, bool)
        self.shifts = 0
        self.path_diagnostics = deque(maxlen=64)
        # A cell intersecting the inner bank is hard-blocked. Crop-edge allowances cannot
        # authorize it: even its circumscribed circle must lie inside the measured polygon.
        iy, ix = np.nonzero(self.domain)
        points = (np.column_stack((ix, iy))+self.k0+.5)*cell
        distance2 = np.full(len(points), np.inf)
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            d = b-a
            u = np.clip(((points-a)*d).sum(axis=1)/max(float(d@d), 1e-20), 0., 1.)
            distance2 = np.minimum(distance2, ((points-a-u[:, None]*d)**2).sum(axis=1))
        self.inside_bank = np.zeros(self.shape, bool)
        self.inside_bank[iy, ix] = distance2 >= cell*cell/2+1e-10
        self.cls[:] = pc.BLOCKED
        self.cls[self.inside_bank] = pc.RICE
        self.conf[:] = 1.
        self.display_mask = rasterize(ring, self)
        # Show a narrow hard boundary without transmitting the 64 m outside padding.
        from scipy.ndimage import binary_dilation
        self.display_mask = binary_dilation(self.display_mask, iterations=2)
        self.refresh()

    def follow(self, pose):
        pass  # fixed, bounded surveyed extent; no uninitialized tiles can enter the field

    def remember_crop(self):
        pass  # the surveyed domain, not perception, defines the crop inventory

    def apply_delta(self, rows, avail_s, ground_z=None, tall_m=1.4):
        """Only fresh live safety evidence is accepted; all crop/free labels leave progress intact."""
        rows = rows[rows['layer'] == 1]
        ix = rows['kx'].astype(np.int64)-self.k0[0]
        iy = rows['ky'].astype(np.int64)-self.k0[1]
        ok = (ix >= 0) & (iy >= 0) & (ix < self.shape[1]) & (iy < self.shape[0])
        self.outside += int((~ok).sum())
        rows, ix, iy = rows[ok], ix[ok], iy[ok]
        known = ((rows['active'] != 0) & (rows['semantic'] <= pc.BLOCKED)
                 & (rows['observed_s'] >= self.safety_observed_s[iy, ix]))
        rows, ix, iy = rows[known], ix[known], iy[known]
        # Unknown/carved cells never erase an obstacle. A subsequent classified observation
        # is required, and freshness remains tied to that real observation, not to the prior.
        self.safety_observed_s[iy, ix] = rows['observed_s']
        self.obstacles[iy, ix] = rows['semantic'] == pc.BLOCKED
        self.cls[iy, ix] = np.where(self.inside_bank[iy, ix] & ~self.obstacles[iy, ix],
                                   pc.RICE, pc.BLOCKED)
        # t_obs intentionally remains the prior epoch. A new crop label must not revoke
        # measured cutting/traversal evidence, while current BLOCKED still wins every lookup.
        self._recolor(iy, ix)
        self.version += 1
        self.updates += 1
        self.last_delta_s = avail_s
        return len(rows)

    def harvest(self, points, t, *, cutter=False, forward=True):
        # Reverse may retrace existing harvested ground; it cannot manufacture new progress.
        if not forward and not cutter:
            ix, iy, ok = self.index(points[:, 0], points[:, 1])
            points = points[ok][self.harvested[iy[ok], ix[ok]]]
        super().harvest(points, t, cutter=cutter, forward=forward)

    def note_harvest(self, iy, ix):
        self.changed.update(map(tuple, (np.column_stack((ix, iy))+self.k0).tolist()))

    def world_harvest(self):
        iy, ix = np.nonzero(self.harvested)
        return np.column_stack((ix, iy))+self.k0, self.effective(iy, ix)

    def world_progress(self):
        iy, ix = np.nonzero(self.display_mask)
        # The wire image includes the safety overlay; crop_seen/harvested remain independent.
        return np.column_stack((ix, iy))+self.k0, self.effective(iy, ix)

    def snapshot(self, frame):
        return dict(super().snapshot(frame), survey_id=self.survey_id,
                    progress_source='surveyed_boundary', field_ring=self.ring.copy())

    def restore(self, data, frame):
        if (str(data.get('progress_source', '')) != 'surveyed_boundary'
                or str(data.get('survey_id', '')) != self.survey_id
                or not np.array_equal(data['crop_seen'], self.domain)
                or np.any(data['harvested'] & ~self.inside_bank)):
            raise ValueError('checkpoint surveyed field/progress policy mismatch')
        # HarvestGrid restores only coverage, never stale obstacle observations.
        super().restore(data, frame)
        self.changed.clear()
        iy, ix = np.nonzero(self.harvested)
        self.note_harvest(iy, ix)
