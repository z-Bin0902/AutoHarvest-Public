"""Boundary-preserving surface graph; no size cap or class-by-intensity mapping."""
import numpy as np
from scipy.spatial import cKDTree
from .core import neighbor_edges


def protected_components(count, edges, costs, forbidden):
    """Merge neighbours while preserving every explicit cannot-link pair."""
    parent=np.arange(count);members=[{i} for i in range(count)];blocked=[set() for _ in range(count)]
    for a,b in forbidden:
        if a==b:raise ValueError('cannot-link inside one surface cell')
        blocked[a].add(int(b));blocked[b].add(int(a))
    def root(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for k in np.argsort(costs,kind='stable'):
        a,b=map(root,edges[k])
        if a==b or not members[a].isdisjoint(blocked[b]):continue
        if len(members[a])<len(members[b]):a,b=b,a
        parent[b]=a;members[a].update(members[b]);blocked[a].update(blocked[b]);members[b].clear();blocked[b].clear()
    roots=np.array([root(i) for i in range(count)])
    _,labels=np.unique(roots,return_inverse=True)
    return labels.astype(np.uint32)+1


def local_surface(cov,counts):
    n=len(counts);relief=np.full(n,np.nan);slope=np.zeros((n,2))
    good=(counts>=3)&(np.linalg.eigvalsh(cov[:,:2,:2])[:,0]>.0004)
    if np.any(good):
        slope[good]=np.linalg.solve(cov[good,:2,:2],cov[good,:2,2])
        relief[good]=np.sqrt(np.maximum(0,cov[good,2,2]-np.sum(cov[good,2,:2]*slope[good],axis=1)))
    return relief,slope,good


def boundary_graph(keys,means,cov,counts,z,iq,ic,c,inherited=None):
    n=len(keys);local,slope,plane=local_surface(cov,counts)
    _,idx=cKDTree(means[:,:2]).query(means[:,:2],k=min(c['context_neighbors'],n),distance_upper_bound=c['context_radius_m'])
    idx=np.asarray(idx).reshape(n,-1)
    edges=neighbor_edges(np.column_stack((keys,np.zeros(n,dtype=np.int64))))
    pairs=edges
    a,b=pairs.T if len(pairs) else (np.empty(0,dtype=int),np.empty(0,dtype=int))
    enough=(counts[a]>=c['boundary_min_points'])&(counts[b]>=c['boundary_min_points'])
    # Remove a measured smooth slope before testing a height step.
    smooth=plane&(local<.05)&(np.linalg.norm(slope,axis=1)<c['ground_max_slope'])
    predicted=np.zeros(len(a));both=smooth[a]&smooth[b]
    predicted[both]=np.sum((slope[a[both]]+slope[b[both]])*.5*(means[b[both],:2]-means[a[both],:2]),axis=1)
    height_jump=np.abs(z[b,1]-z[a,1]-predicted);spread=z[:,2]-z[:,0]
    height_uncertainty=2.*np.sqrt((spread[a]/2.563)**2/np.minimum(counts[a],20)+(spread[b]/2.563)**2/np.minimum(counts[b],20))
    height_cut=enough&(height_jump>c['boundary_height_m'])&(height_jump>height_uncertainty)
    # A significant intensity shift can exist even when the IQRs overlap.
    width=iq[:,2]-iq[:,0]
    intensity_uncertainty=2.*1.253/1.349*np.sqrt(width[a]**2/np.maximum(np.minimum(ic[a],20),1)+width[b]**2/np.maximum(np.minimum(ic[b],20),1))
    intensity_jump=np.abs(iq[a,1]-iq[b,1])
    intensity_cut=(ic[a]>=c['boundary_min_points'])&(ic[b]>=c['boundary_min_points'])&(intensity_jump>c['boundary_intensity'])&(intensity_jump>intensity_uncertainty)
    shape_cut=enough&np.isfinite(local[a])&np.isfinite(local[b])&(np.abs(local[a]-local[b])>c['boundary_relief_m'])&(np.abs(spread[a]-spread[b])>.12)
    # A persistent spatial edge, not isolated texture, becomes a hard constraint.
    # Legacy cuts are audited here, not blindly promoted to hard constraints.
    inherited_set=set(map(tuple,np.sort(inherited,axis=1))) if inherited is not None else set()
    inherited_mask=np.array([tuple(pair) in inherited_set for pair in pairs],dtype=bool)
    if len(pairs):
        mid=(means[a,:2]+means[b,:2])*.5;axis=np.argmax(np.abs(keys[b]-keys[a]),axis=1)
        nearby=cKDTree(mid).query_ball_point(mid,2.1*c['cell_m'])
        def persistent(mask,sign):
            confirmed=np.zeros(len(mask),dtype=bool)
            for k in np.flatnonzero(mask):
                peers=np.asarray(nearby[k]);support=mask[peers]&(axis[peers]==axis[k])&(sign[peers]==sign[k])
                # Require another consistent edge nearby.
                confirmed[k]=np.count_nonzero(support)>=2
            return confirmed
        height_cut=persistent(height_cut,np.sign(z[b,1]-z[a,1]-predicted))
        intensity_cut=persistent(intensity_cut,np.sign(iq[b,1]-iq[a,1]))
        shape_cut=persistent(shape_cut,np.sign(local[b]-local[a]))
    hard=height_cut|intensity_cut|shape_cut
    forbidden=pairs[hard]
    if len(edges):
        u,v=edges.T;cost=np.abs(z[u,1]-z[v,1])/c['boundary_height_m']
        cost+=np.nan_to_num(np.abs(iq[u,1]-iq[v,1]),nan=0.)/c['boundary_intensity']
        cost+=np.nan_to_num(np.abs(local[u]-local[v]),nan=0.)/c['boundary_relief_m']
    else:cost=np.empty(0)
    regions=protected_components(n,edges,cost,forbidden);safe=np.minimum(idx,n-1)
    allowed=(idx<n)&(regions[:,None]==regions[safe])
    if len(forbidden) and np.any(regions[forbidden[:,0]]==regions[forbidden[:,1]]):raise ValueError('boundary constraint bypassed')
    boundary_edges=edges[regions[edges[:,0]]!=regions[edges[:,1]]] if len(edges) else edges
    boundary_cells=np.zeros(n,dtype=bool)
    if len(boundary_edges):boundary_cells[boundary_edges.ravel()]=True
    return dict(context_indices=idx,context_allowed=allowed,regions=regions,forbidden_pairs=forbidden,
                boundary_edges=boundary_edges,boundary_cells=boundary_cells,local_relief=local,
                boundary_report=dict(surface_regions=int(regions.max()) if n else 0,
                surface_forbidden_pairs=len(forbidden),surface_boundary_edges=len(boundary_edges),
                surface_boundary_bypass=0,feature_context_cross_boundary_pairs=0,
                detected_height_pairs=int(height_cut.sum()),detected_intensity_pairs=int(intensity_cut.sum()),
                detected_shape_pairs=int(shape_cut.sum()),inherited_surface_candidates=int(inherited_mask.sum()),
                inherited_confirmed_boundaries=int((inherited_mask&hard).sum())))


def inherited_xy_boundaries(result,inverse):
    """Lift 3D graph cuts to XY columns; report unsplittable within-column cuts."""
    links=np.unique(np.column_stack((result['inverse'],inverse)),axis=0);mapping={}
    for voxel,column in links:mapping.setdefault(int(voxel),[]).append(int(column))
    pairs=[];within=0
    for a,b in result['boundary_edges']:
        for ca in mapping[int(a)]:
            for cb in mapping[int(b)]:
                if ca==cb:within+=1
                else:pairs.append((min(ca,cb),max(ca,cb)))
    return np.unique(np.asarray(pairs,dtype=int).reshape(-1,2),axis=0),within
