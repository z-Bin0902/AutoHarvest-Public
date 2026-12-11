"""Tile-backed field history with a fixed-size, moving raster for local planning."""
from types import SimpleNamespace
import numpy as np
from . import planning_core as pc
from .harvest_grid import HarvestGrid


class FieldOverview(SimpleNamespace):
    index = pc.PlanningGrid.index

    def classes_at(self, x, y):
        ix, iy, ok = self.index(x, y)
        out = np.full(np.shape(x), pc.NEVER, np.uint8)
        observed = self.cls[iy[ok], ix[ok]]
        out[ok] = np.where(self.harvested[iy[ok], ix[ok]] & (observed != pc.BLOCKED), pc.HARVESTED, observed)
        return out


class FieldGrid(HarvestGrid):
    # 16 m tiles, 192 m local window. The 60 m boundary and 48 m regularization windows fit after each shift.
    tile = 64
    span = 12

    def __init__(self, cell=.25):
        low = -self.tile * (self.span // 2)
        super().__init__(self._bounds((low, low), self.span*self.tile, cell), cell)
        self.occupied = set()
        self.archived = {}
        self.layers = tuple(name for name, value in vars(self).items()
                            if isinstance(value,np.ndarray) and value.shape[:2] == self.shape)
        self.shifts = 0

    @staticmethod
    def _bounds(k0, width, cell):
        x, y = k0
        return (x*cell, y*cell, (x+width-1)*cell, (y+width-1)*cell)

    def _slice(self, key, origin):
        x, y = np.asarray(key)*self.tile-origin
        if 0 <= x < self.shape[1] and 0 <= y < self.shape[0]:
            return np.s_[y:y+self.tile, x:x+self.tile]
        return None

    def _tile_grid(self, key):
        tile = HarvestGrid(self._bounds(np.asarray(key)*self.tile,self.tile,self.cell),self.cell)
        tile.height_cfg, tile.use_reg = self.height_cfg, self.use_reg
        tile.unswept_harvested_is_crop = self.unswept_harvested_is_crop
        return tile

    def follow(self, pose):
        """Move only in tile steps. Cache leaving tiles and restore returning tiles by their world keys."""
        key = np.floor(np.asarray(pose[:2])/(self.tile*self.cell)).astype(np.int64)
        target = (key-self.span//2)*self.tile
        if np.max(np.abs(target-self.k0)) < 2*self.tile:
            return
        window = HarvestGrid(self._bounds(target,self.span*self.tile,self.cell),self.cell)
        for k in self.occupied:
            old, new = self._slice(k,self.k0), self._slice(k,target)
            if old is None and new is None:
                continue
            src, region = (self, old) if old is not None else (self.archived.pop(k), np.s_[:,:])
            if new is None:
                dest = self.archived[k] = self._tile_grid(k)
                new = np.s_[:,:]
            else:
                dest = window
            for name in self.layers:
                getattr(dest,name)[new] = getattr(src,name)[region]
        for name in self.layers:
            setattr(self,name,getattr(window,name))
        self.k0 = target
        self.version += 1
        self.shifts += 1

    def apply_delta(self, rows, avail_s, ground_z=None, tall_m=1.4):
        rows = rows[rows['layer']==1]
        if not len(rows):
            return 0
        # One integer per tile avoids sorting structured rows or copying point payloads to group them.
        tx = rows['kx'].astype(np.int64)//self.tile
        ty = rows['ky'].astype(np.int64)//self.tile
        ids = (tx << 32) | (ty & 0xffffffff)
        local = ((tx*self.tile >= self.k0[0]) & (tx*self.tile < self.k0[0]+self.shape[1]) &
                 (ty*self.tile >= self.k0[1]) & (ty*self.tile < self.k0[1]+self.shape[0]))
        for number in np.unique(ids):
            low = int(number) & 0xffffffff
            k = (int(number) >> 32, low if low < 2**31 else low-2**32)
            self.occupied.add(k)
            if self._slice(k,self.k0) is not None:
                continue
            if k not in self.archived:
                self.archived[k] = self._tile_grid(k)
            tile = self.archived[k]
            tile.ground_is_road = self.ground_is_road
            tile.apply_delta(rows[ids==number],avail_s,ground_z,tall_m)
            tile.remember_crop()
        if local.any():
            super().apply_delta(rows if local.all() else rows[local],avail_s,ground_z,tall_m)
            self.remember_crop()
        return len(rows)

    def note_harvest(self, iy, ix):
        keys = np.column_stack((ix+self.k0[0], iy+self.k0[1]))
        self.changed.update(map(tuple,keys.tolist()))
        self.occupied.update(map(tuple,np.unique(keys//self.tile,axis=0).tolist()))

    def _tiles(self):
        for key in self.occupied:
            region = self._slice(key,self.k0)
            if region is None:
                yield key,self.archived[key],np.s_[:,:]
            else:
                yield key,self,region

    def overview(self, outline=None):
        # Only three lightweight layers are needed by whole-field closure and coverage.
        # Keep an unknown border for the exterior component, including on tile boundaries.
        keys = np.asarray(list(self.occupied) or [self.k0//self.tile],dtype=np.int64)
        if outline is not None:
            field_tiles = np.floor(np.asarray(outline)/(self.cell*self.tile)).astype(np.int64)
            keys = np.vstack((keys, field_tiles.min(axis=0), field_tiles.max(axis=0)))
        low = keys.min(axis=0)*self.tile-1
        size = (keys.max(axis=0)+1)*self.tile+1-low
        if int(size[0])*int(size[1]) > 16_000_000:
            raise ValueError('whole-field overview exceeds 16 million cells; split the mission extent')
        shape = tuple(size[::-1])
        result = FieldOverview(k0=low,shape=shape,cell=self.cell,cls=np.full(shape,pc.NEVER,np.uint8),
                               crop_seen=np.zeros(shape,bool),crop_assumed=np.zeros(shape,bool),
                               harvested=np.zeros(shape,bool))
        for key,src,sl in self._tiles():
            x,y=np.asarray(key)*self.tile-low
            dest=np.s_[y:y+self.tile,x:x+self.tile]
            for name in ('cls','crop_seen','crop_assumed','harvested'):
                getattr(result,name)[dest]=getattr(src,name)[sl]
        return result

    def world_harvest(self):
        coords, classes = [], []
        for k,src,sl in self._tiles():
            iy,ix = np.nonzero(src.harvested[sl])
            if not len(ix):continue
            xy=np.column_stack((ix,iy))+np.asarray(k)*self.tile
            coords.append(xy)
            classes.append(src.effective(xy[:,1]-src.k0[1],xy[:,0]-src.k0[0]))
        return (np.concatenate(coords),np.concatenate(classes)) if coords else (np.empty((0,2),np.int64),np.empty(0,np.uint8))

    def snapshot(self, frame):
        overview=self.overview()
        return dict(harvested=overview.harvested,crop_seen=overview.crop_seen,
                    crop_assumed=overview.crop_assumed,classes=overview.cls,
                    k0=overview.k0,cell=self.cell,frame=frame,geometry_id=self.geometry_id)

    def restore(self, data, frame):
        if str(data['geometry_id'])!=self.geometry_id or str(data['frame'])!=frame or float(data['cell'])!=self.cell:
            raise ValueError('checkpoint frame, cell or geometry mismatch')
        harvested,crop=data['harvested'],data['crop_seen']
        cls=data['classes'] if 'classes' in data else np.full(crop.shape,pc.NEVER,np.uint8)
        assumed=data['crop_assumed'] if 'crop_assumed' in data else np.zeros(crop.shape,bool)
        if harvested.ndim!=2 or crop.shape!=harvested.shape or cls.shape!=crop.shape or assumed.shape!=crop.shape:
            raise ValueError('checkpoint layers mismatch')
        y,x=np.nonzero(crop|assumed|harvested|(cls!=pc.NEVER))
        xy=np.column_stack((x,y))+np.asarray(data['k0'],dtype=np.int64)
        tiles=xy//self.tile
        for key_array in np.unique(tiles,axis=0):
            key=tuple(key_array.tolist())
            pick=np.all(tiles==key_array,axis=1)
            self.occupied.add(key)
            if self._slice(key,self.k0) is None:
                dest=self.archived[key]=self._tile_grid(key)
            else:
                dest=self
            ix,iy=(xy[pick]-dest.k0).T
            at=(y[pick],x[pick])
            dest.harvested[iy,ix]=harvested[at]
            dest.crop_seen[iy,ix]=crop[at]
            dest.crop_assumed[iy,ix]=assumed[at]
            dest.cls[iy,ix]=cls[at]
            dest._recolor(iy,ix)
        self.changed.update(map(tuple,xy[harvested[y,x]].tolist()))
        self.version+=1
