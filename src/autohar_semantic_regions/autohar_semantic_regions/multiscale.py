"""Coarse-to-fine surface partitions, distribution-aware merging and dirty tile cache.

The 2D lattice indexes observed surfaces, not a ground map. No source point is removed.
"""
import numpy as np
from scipy.spatial import cKDTree
from .core import neighbor_edges
from .boundary_graph import local_surface
from .region_math import quantiles, feature_distance, lookup_cells


class MultiscalePartition:
    def __init__(self):
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def build(self, keys, means, cov, counts, z, iq, ic, c):
        n = len(keys)
        local, slope, plane = local_surface(cov, counts)
        span = z[:, 2] - z[:, 0]
        # A common smooth trend prevents a continuous slope from becoming height steps.
        good = plane & (local < .05) & (np.linalg.norm(slope, axis=1) <= c['ground_max_slope'])
        trend = np.median(slope[good], axis=0) if np.any(good) else np.zeros(2)
        height = z[:, 1] - means[:, :2] @ trend
        rough = np.where(np.isfinite(local), local, span / 2.563)
        desc = np.column_stack((height, span, rough, iq[:, 1], iq[:, 2] - iq[:, 0]))
        scales = np.array([c['boundary_height_m'], .20, c['boundary_relief_m'],
                           c['boundary_intensity'], 40.])
        edges = neighbor_edges(np.column_stack((keys, np.zeros(n, dtype=np.int64))))
        side = int(round(c['coarse_cell_m'] / c['cell_m']))
        tiles, tile_inv = np.unique(keys // side, axis=0, return_inverse=True)
        rows_by_tile = [np.flatnonzero(tile_inv == i) for i in range(len(tiles))]
        signatures = []
        reusable = []
        # Cache only observed tiles. All current statistics are refreshed before this test.
        for tile, rows in zip(tiles, rows_by_tile):
            finite = np.isfinite(desc[rows])
            signature = (keys[rows].copy(), desc[rows].copy(), counts[rows] >= c['boundary_min_points'])
            old = self.cache.get(tuple(tile))
            # Match shared spatial cells, not the entire scan's sampling pattern.
            # An added/missing return must not invalidate every cell in a large tile.
            stable_groups=[]
            if old is not None:
                matches=lookup_cells(old[0][0],keys[rows])
                shared=matches<len(old[0][0]);safe=np.minimum(matches,len(old[0][0])-1)
                old_desc=old[0][1][safe]
                changes=feature_distance(np.abs(desc[rows]-old_desc)/scales)
                safe_support=shared&(signature[2]==old[0][2][safe])&(changes<=1.)
                safe_support&=np.all(finite==np.isfinite(old_desc),axis=1)
                if len(old)>2:safe_support&=~old[2][safe]
                for group in old[1]:
                    local=np.flatnonzero(safe_support&np.isin(matches,group))
                    if len(local)<4:continue
                    new_profile=quantiles(desc[rows[local]],(.5,))[0]
                    old_profile=quantiles(old_desc[local],(.5,))[0]
                    if feature_distance(np.abs(new_profile-old_profile)/scales)<=c['reuse_feature_fraction']:
                        stable_groups.append(local)
            signatures.append(signature)
            reusable.append(stable_groups)
        stable_mask=np.zeros(n,dtype=bool)
        for rows,groups in zip(rows_by_tile,reusable):
            for group in groups:stable_mask[rows[group]]=True
        if self.cache:
            old_keys=np.concatenate([value[0][0] for value in self.cache.values()])
            missing=old_keys[lookup_cells(keys,old_keys)==n]
            if len(missing):
                neighbours=lookup_cells(keys,missing[:,None,:]+np.array([[1,0],[-1,0],[0,1],[0,-1]])[None,:,:])
                stable_mask[neighbours[neighbours<n]]=False
        # Recheck a one-cell halo around new/changed observations and old boundaries.
        if len(edges):
            touching=edges[~stable_mask[edges].all(axis=1)]
            stable_mask[touching.ravel()]=False
        leaves = []
        split_count = 0
        reused = 0
        new_cache = {}

        profile_cache={}
        def profile(rows):
            key=tuple(rows)
            if key not in profile_cache:
                use=rows[counts[rows]>=c['boundary_min_points']]
                profile_cache[key]=quantiles(desc[use],(.5,))[0]
            return profile_cache[key]

        def distance(a, b):
            delta = np.abs(a-b) / scales
            # Shape distributions describe vegetation texture without requiring a plane.
            return float(feature_distance(delta))

        def divide(rows, origin, width, dest):
            nonlocal split_count
            if width == 1 or len(rows) < c['split_min_cells']:
                dest.append(rows)
                return
            half = width // 2
            quadrant = (keys[rows, 0] >= origin[0]+half).astype(int)*2 + (keys[rows, 1] >= origin[1]+half)
            groups = [rows[quadrant == j] for j in range(4)]
            supported = [r for r in groups if np.count_nonzero(counts[r] >= c['boundary_min_points']) >= 2]
            profiles = [profile(r) for r in supported]
            heterogeneous = any(distance(a,b) > 1. for i,a in enumerate(profiles) for b in profiles[i+1:])
            # A narrow feature can disappear in quadrant medians. Require spatially
            # connected, repeated deviations before asking for finer analysis.
            center = profile(rows)
            deviations = np.nan_to_num(np.abs(desc[rows]-center)/scales, nan=0.)
            extreme = np.max(deviations, axis=1) > 2.
            if np.count_nonzero(extreme) >= max(3, int(.20*len(rows))):
                heterogeneous = True
            if not heterogeneous:
                dest.append(rows)
                return
            split_count += 1
            for j, group in enumerate(groups):
                if len(group):
                    offset = np.array([j//2, j%2])*half
                    divide(group, origin+offset, half, dest)

        for tile, rows, signature, groups in zip(tiles, rows_by_tile, signatures, reusable):
            local_leaves = []
            for group in groups:
                stable=rows[group][stable_mask[rows[group]]]
                if len(stable):local_leaves.append(stable);reused+=len(stable)
            changed=rows[~stable_mask[rows]]
            if len(changed):divide(changed,tile*side,side,local_leaves)
            index = {int(row): i for i,row in enumerate(rows)}
            new_cache[tuple(tile)] = (signature, [np.array([index[int(r)] for r in leaf]) for leaf in local_leaves])
            leaves.extend(local_leaves)
        self.cache = new_cache

        # Fine cells remain connected only through observed face neighbours. A coarse
        # window must never join two disconnected islands across an unobserved gap.
        cell_leaf = np.empty(n, dtype=int)
        for i, rows in enumerate(leaves):
            cell_leaf[rows] = i
        leaf_profile = np.array([profile(rows) for rows in leaves])
        # Examine contacts using small strips on BOTH sides. This refines the boundary
        # without promoting every isolated crop return to a hard edge.
        contact_hard = np.zeros(len(edges), dtype=bool)
        reasons = np.zeros((len(edges), 3), dtype=bool)
        costs=feature_distance(np.abs(leaf_profile[cell_leaf[edges[:,0]]]-leaf_profile[cell_leaf[edges[:,1]]])/scales) if len(edges) else np.empty(0)
        contact_rows=np.flatnonzero(costs>1.)
        if len(contact_rows):
            a,b=edges[contact_rows].T;direction=keys[b]-keys[a]
            tangent=np.column_stack((-direction[:,1],direction[:,0]))
            depth=np.repeat([0,1],3);lateral=np.tile([-1,0,1],2)
            offsets=tangent[:,None,:]*lateral[None,:,None]
            left=keys[a,None,:]+offsets-direction[:,None,:]*depth[None,:,None]
            right=keys[b,None,:]+offsets+direction[:,None,:]*depth[None,:,None]
            idx=lookup_cells(keys,np.stack((left,right),axis=1));safe=np.minimum(idx,n-1)
            values=desc[safe].copy();valid=(idx<n)&(counts[safe]>=c['boundary_min_points'])
            values[~valid]=np.nan
            med=quantiles(values,(.5,),axis=2)[0]
            d=np.nan_to_num(np.abs(med[:,0]-med[:,1])/scales,nan=0.)
            supported=(idx<n).sum(axis=2).min(axis=1)>=2
            reasons[contact_rows]=np.column_stack((d[:,0]>1.,d[:,3]>1.,np.linalg.norm(d[:,:3],axis=1)>1.))&supported[:,None]
            contact_hard[contact_rows]=reasons[contact_rows].any(axis=1)

        # Coarse leaves are proposals, not fixed labels. Merge adjacent leaves only
        # with both a compatible contact and a bounded whole-region feature range.
        parent = np.arange(n)
        members = [{i} for i in range(n)]
        blocked = [set() for _ in range(n)]
        for a,b in edges[contact_hard]:
            blocked[a].add(int(b)); blocked[b].add(int(a))
        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        # Region ranges use leaf DISTRIBUTIONS, not the extremes of individual returns.
        finite_profile = np.nan_to_num(leaf_profile[cell_leaf], nan=0.)
        lower = finite_profile.copy(); upper = finite_profile.copy()
        valid = np.isfinite(leaf_profile[cell_leaf])
        lower[~valid] = np.inf; upper[~valid] = -np.inf
        accepted = 0
        for k in np.argsort(costs,kind='stable'):
            if contact_hard[k] or costs[k] > 1.:
                continue
            a,b = map(root,edges[k])
            if a == b or not members[a].isdisjoint(blocked[b]):
                continue
            low = np.minimum(lower[a],lower[b]); high = np.maximum(upper[a],upper[b])
            if np.any((high-low)/scales > c['merge_feature_span']):
                continue
            # Apply the SAME joint compatibility to the whole merged region.
            # Pairwise-compatible bridge patches cannot bypass a global difference.
            if feature_distance(np.maximum(high-low,0.)/scales)>1.:
                continue
            if len(members[a]) < len(members[b]):a,b=b,a
            parent[b]=a;members[a].update(members[b]);blocked[a].update(blocked[b])
            members[b].clear();blocked[b].clear();lower[a]=low;upper[a]=high;accepted+=1
        _, regions = np.unique([root(i) for i in range(n)],return_inverse=True)
        regions = regions.astype(np.uint32)+1
        boundary = edges[regions[edges[:,0]] != regions[edges[:,1]]] if len(edges) else edges
        forbidden = edges[contact_hard]
        if len(forbidden) and np.any(regions[forbidden[:,0]] == regions[forbidden[:,1]]):
            raise ValueError('multiscale boundary bypass')
        mask = np.zeros(n,dtype=bool)
        if len(boundary):mask[boundary.ravel()]=True
        for tile,rows in zip(tiles,rows_by_tile):
            cached=self.cache[tuple(tile)]
            self.cache[tuple(tile)]=(cached[0],cached[1],mask[rows].copy())
        _,idx = cKDTree(means[:,:2]).query(means[:,:2],k=min(c['context_neighbors'],n),distance_upper_bound=c['context_radius_m'])
        idx = np.asarray(idx).reshape(n,-1); safe = np.minimum(idx,n-1)
        return dict(context_indices=idx,context_allowed=(idx<n)&(regions[:,None]==regions[safe]),
                    regions=regions,forbidden_pairs=forbidden,boundary_edges=boundary,boundary_cells=mask,
                    local_relief=local,region_descriptors=desc,
                    boundary_report=dict(surface_regions=int(regions.max()),surface_forbidden_pairs=len(forbidden),
                    surface_boundary_edges=len(boundary),surface_boundary_bypass=0,feature_context_cross_boundary_pairs=0,
                    detected_height_pairs=int(reasons[:,0].sum()),detected_intensity_pairs=int(reasons[:,1].sum()),
                    detected_shape_pairs=int(reasons[:,2].sum()),coarse_tiles=len(tiles),coarse_split_operations=split_count,
                    coarse_leaves=len(leaves),reused_partition_cells=reused,recomputed_partition_cells=n-reused,
                    region_merges=accepted,partition_cache_tiles=len(self.cache)))
