"""Bounded geometry graph and camera evidence; no torch, training or pose fitting."""
from time import perf_counter
from collections import deque
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import minimum_filter, maximum_filter
from pkg_harvester_localization.harvest_map import mount_rotation, self_mask
from autohar_lidar_camera_preview.projection import project_points

UNKNOWN = 65535
DEFAULTS = dict(voxel_m=0.25, max_points=250000, max_cells=40000, region_span_m=0.0,
                max_centroid_distance_voxels=1.8, roughness_difference=0.10,
                normal_angle_deg=35.0, normal_min_points=6, min_planarity=0.55,
                height_jump_m=0.30, intensity_jump=25.0, boundary_min_points=3,
                image_confidence=0.55, boundary_margin_px=3,
                occlusion_block_px=8, occlusion_tolerance_m=0.20,
                min_support_pixels=3, vote_purity=0.75, context_weight=0.5)


def checked_config(values=None):
    c=dict(DEFAULTS);c.update(values or {})
    unknown=set(c)-set(DEFAULTS)
    if unknown: raise ValueError("unknown settings: "+str(sorted(unknown)))
    if not all(np.isfinite(v) for v in c.values()): raise ValueError("nonfinite setting")
    for k in ["max_points","max_cells","normal_min_points","boundary_margin_px","occlusion_block_px","min_support_pixels","boundary_min_points"]:
        if int(c[k])!=c[k]: raise ValueError(k+" must be an integer")
        c[k]=int(c[k])
    if not .05<=c['voxel_m']<=2 or not 1<=c['max_points']<=250000 or not 1<=c['max_cells']<=40000:
        raise ValueError("point/cell/voxel bounds exceeded")
    if c['region_span_m']!=0 and not c['voxel_m']<=c['region_span_m']<=10:
        raise ValueError('region span must be zero (continuous) or voxel_m..10 m')
    if not 0<c['max_centroid_distance_voxels']<=3 or not 0<=c['normal_angle_deg']<=90 or c['normal_min_points']<3:
        raise ValueError("invalid adjacency setting")
    if not 0<=c['height_jump_m']<=10 or not 0<=c['intensity_jump']<=65535 or not 1<=c['boundary_min_points']<=100:
        raise ValueError('invalid height/intensity boundary setting')
    for k in ['roughness_difference','min_planarity','image_confidence','vote_purity','context_weight']:
        if not 0<=c[k]<=1: raise ValueError(k+" must be in [0,1]")
    if not 0<=c['boundary_margin_px']<=20 or not 1<=c['occlusion_block_px']<=32 or not 0<=c['occlusion_tolerance_m']<=1 or c['min_support_pixels']<1:
        raise ValueError("invalid image evidence setting")
    return c


def components(count, edges):
    if count==0:return np.empty(0,dtype=np.uint32)
    if not len(edges):return np.arange(1,count+1,dtype=np.uint32)
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(count,count)).tocsr()
    _,labels=connected_components(graph,directed=False)
    return labels.astype(np.uint32)+1



def bounded_regions(count, edges, centers, span):
    """Compatible connected regions; a positive span opts into legacy local patches."""
    if span==0:return components(count,edges)
    labels=np.zeros(count,dtype=np.uint32)
    if not count:return labels
    if not len(edges):return np.arange(1,count+1,dtype=np.uint32)
    a,b=edges.T
    graph=coo_matrix((np.ones(2*len(edges)),(np.r_[a,b],np.r_[b,a])),shape=(count,count)).tocsr()
    number=0;half=span/2
    for seed in range(count):
        if labels[seed]:continue
        number+=1;labels[seed]=number;pending=deque([seed]);origin=centers[seed]
        while pending:
            current=pending.popleft()
            for other in graph.indices[graph.indptr[current]:graph.indptr[current+1]]:
                if labels[other]:continue
                delta=centers[other]-origin
                if abs(delta[0])<=half and abs(delta[1])<=half and abs(delta[2])<=half:
                    labels[other]=number;pending.append(other)
    return labels


def neighbor_edges(keys):
    """Face-neighbor lookup on integer cells; no all-points KNN search."""
    if len(keys)==0:return np.empty((0,2),dtype=np.int64)
    shifted=keys-keys.min(axis=0);shape=shifted.max(axis=0)+1
    stride=np.array([shape[1]*shape[2],shape[2],1],dtype=np.int64)
    linear=shifted@stride;edges=[]
    for axis in range(3):
        src=np.flatnonzero(shifted[:,axis]+1<shape[axis]);target=linear[src]+stride[axis]
        idx=np.searchsorted(linear,target);ok=idx<len(linear)
        src,idx,target=src[ok],idx[ok],target[ok];ok=linear[idx]==target
        edges.append(np.column_stack((src[ok],idx[ok])))
    return np.concatenate(edges) if edges else np.empty((0,2),dtype=np.int64)



def grouped_quartiles(values,groups,count):
    """Finite-value 25/50/75 percentiles, matching linear NumPy quantiles."""
    values=np.asarray(values,dtype=np.float64);groups=np.asarray(groups,dtype=np.int64)
    valid=np.isfinite(values);values=values[valid];groups=groups[valid]
    sizes=np.bincount(groups,minlength=count)
    result=np.full((count,3),np.nan)
    if not len(values):return result,sizes
    order=np.lexsort((values,groups));values=values[order]
    starts=np.cumsum(sizes)-sizes;present=np.flatnonzero(sizes)
    for column,q in enumerate([.25,.5,.75]):
        pos=(sizes[present]-1)*q;lo=np.floor(pos).astype(np.int64);hi=np.ceil(pos).astype(np.int64)
        result[present,column]=values[starts[present]+lo]*(1-(pos-lo))+values[starts[present]+hi]*(pos-lo)
    return result,sizes


def boundary_cuts(a,b,stats,counts,minimum,jump):
    """Cut only supported, separated distributions with a large median jump."""
    if jump==0:return np.zeros(len(a),dtype=bool)
    enough=(counts[a]>=minimum)&(counts[b]>=minimum)
    separated=(stats[a,0]>stats[b,2])|(stats[b,0]>stats[a,2])
    return enough&separated&(np.abs(stats[a,1]-stats[b,1])>jump)


def geometry_regions(xyz, geometry, settings=None, intensity=None):
    started=perf_counter();c=checked_config(settings);xyz=np.asarray(xyz,dtype=np.float64)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)>c['max_points']:raise ValueError("expected bounded Nx3 cloud")
    if intensity is not None:
        intensity=np.asarray(intensity,dtype=np.float64)
        if intensity.shape!=(len(xyz),):raise ValueError('intensity must have one value per source point')
    finite=np.isfinite(xyz).all(axis=1);distance=np.linalg.norm(xyz,axis=1)
    keep=finite&(distance>=geometry['range_m'][0])&(distance<=geometry['range_m'][1])
    machine=self_mask(xyz,geometry);keep&=~machine;selected=np.flatnonzero(keep)
    status=np.zeros(len(xyz),dtype=np.uint8);status[machine&finite]=2;status[keep]=1
    ref=xyz[selected]@mount_rotation(geometry).T
    keys,inverse,counts=np.unique(np.floor(ref/c['voxel_m']).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    n=len(keys)
    if n>c['max_cells']:raise ValueError("geometry exceeds configured cell bound")
    means=np.zeros((n,3));cov=np.zeros((n,3,3))
    for a in range(3):means[:,a]=np.bincount(inverse,weights=ref[:,a],minlength=n)/counts
    for a in range(3):
        for b in range(a,3):
            cov[:,a,b]=np.bincount(inverse,weights=ref[:,a]*ref[:,b],minlength=n)/counts-means[:,a]*means[:,b]
            cov[:,b,a]=cov[:,a,b]
    eigen,vectors=np.linalg.eigh(cov);eigen=np.maximum(eigen,0)
    rough=eigen[:,0]/np.maximum(eigen.sum(axis=1),1e-12)
    planar=(eigen[:,1]-eigen[:,0])/np.maximum(eigen[:,2],1e-12)
    normals=vectors[:,:,0];reliable=(counts>=c['normal_min_points'])&(planar>=c['min_planarity'])
    edges=neighbor_edges(keys)
    if len(edges):
        a,b=edges.T
        compatible=(np.linalg.norm(means[a]-means[b],axis=1)<=c['max_centroid_distance_voxels']*c['voxel_m'])
        compatible&=np.abs(rough[a]-rough[b])<=c['roughness_difference']
        angle_ok=np.abs(np.sum(normals[a]*normals[b],axis=1))>=np.cos(np.deg2rad(c['normal_angle_deg']))
        compatible&=~(reliable[a]&reliable[b])|angle_ok;edges=edges[compatible]
    # Height jumps are compared across adjacent XY columns, not arbitrary Z slices.
    # Keep full vertical vegetation columns connected; no fixed spatial region-size limit.
    column_keys,cell_columns=np.unique(keys[:,:2],axis=0,return_inverse=True)
    height_stats,height_counts=grouped_quartiles(ref[:,2],cell_columns[inverse],len(column_keys))
    intensity_values=np.full(len(selected),np.nan) if intensity is None else intensity[selected].copy()
    intensity_values[intensity_values<0]=np.nan
    intensity_stats,intensity_counts=grouped_quartiles(intensity_values,inverse,n)
    height_cut=np.zeros(len(edges),dtype=bool);intensity_cut=np.zeros(len(edges),dtype=bool)
    candidate_edges=edges.copy()
    if len(edges):
        a,b=edges.T;ca,cb=cell_columns[a],cell_columns[b]
        height_cut=(ca!=cb)&boundary_cuts(ca,cb,height_stats,height_counts,c['boundary_min_points'],c['height_jump_m'])
        intensity_cut=boundary_cuts(a,b,intensity_stats,intensity_counts,c['boundary_min_points'],c['intensity_jump'])
        edges=edges[~(height_cut|intensity_cut)]
    regions=bounded_regions(n,edges,means,c['region_span_m'])
    if len(edges):edges=edges[regions[edges[:,0]]==regions[edges[:,1]]]
    point_regions=np.zeros(len(xyz),dtype=np.uint32);point_regions[selected]=regions[inverse]
    report=dict(source_points=len(xyz),retained_points=len(selected),self_filtered_points=int((machine&finite).sum()),
                cells=n,regions=int(regions.max()) if n else 0,edges=len(edges),
                region_span_m=c['region_span_m'],height_jump_m=c['height_jump_m'],intensity_jump=c['intensity_jump'],
                height_boundary_edges=int(height_cut.sum()),intensity_boundary_edges=int(intensity_cut.sum()),
                total_boundary_edges=int((height_cut|intensity_cut).sum()),
                intensity_available=intensity is not None,intensity_valid_points=int(intensity_counts.sum()),
                boundary_min_points=c['boundary_min_points'],
                largest_region_points=int(np.bincount(point_regions[selected])[1:].max()) if len(selected) else 0,
                geometry_ms=(perf_counter()-started)*1000)
    return dict(xyz=xyz,selected=selected,inverse=inverse,keys=keys,counts=counts,
                centers_reference=means,normals=normals,roughness=rough,planarity=planar,
                edges=edges,cell_regions=regions,point_regions=point_regions,status=status,report=report,
                intensity_quartiles=intensity_stats,intensity_counts=intensity_counts,
                height_column_keys=column_keys,height_quartiles=height_stats,height_counts=height_counts,
                cell_columns=cell_columns,boundary_edges=candidate_edges[height_cut|intensity_cut])


def local_columns(result, geometry, voxel_m):
    """Observed height distributions, not a ground fit or a global map."""
    xyz=result['xyz'][result['selected']];ref=xyz@mount_rotation(geometry).T
    keys,inv,counts=np.unique(np.floor(ref[:,:2]/voxel_m).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    n=len(keys);centers=np.zeros((n,3));lo=np.full(n,np.inf);hi=np.full(n,-np.inf)
    for a in range(3):centers[:,a]=np.bincount(inv,weights=xyz[:,a],minlength=n)/counts
    mean=np.bincount(inv,weights=ref[:,2],minlength=n)/counts
    var=np.maximum(0,np.bincount(inv,weights=ref[:,2]**2,minlength=n)/counts-mean**2)
    np.minimum.at(lo,inv,ref[:,2]);np.maximum.at(hi,inv,ref[:,2])
    return dict(xyz=centers,ref_z_min=lo,ref_z_max=hi,ref_z_std=np.sqrt(var),point_count=counts)


def associate(result, labels, confidence, projection, class_count, settings=None):
    started=perf_counter();c=checked_config(settings)
    labels=np.asarray(labels);confidence=np.asarray(confidence,dtype=np.float32)
    h,w=int(projection['expected_image_height']),int(projection['expected_image_width'])
    if labels.shape!=(h,w) or confidence.shape!=(h,w) or not np.issubdtype(labels.dtype,np.integer):
        raise ValueError("semantic maps must match nominal camera dimensions and integer labels")
    if not 1<=class_count<=256:raise ValueError("class table must contain 1..256 entries")
    if np.any((labels!=UNKNOWN)&((labels<0)|(labels>=class_count))):raise ValueError("label outside class table")
    if not np.all(np.isfinite(confidence)) or np.any((confidence<0)|(confidence>1)):raise ValueError("invalid confidence map")
    n=len(result['xyz']);cells=len(result['keys']);ids=np.full(n,UNKNOWN,dtype=np.uint16)
    scores=np.zeros(n,dtype=np.float32);status=result['status'].copy()
    selected=result['selected'];inverse=result['inverse']
    uv,depth,local=project_points(result['xyz'][selected],np.asarray(projection['r_camera_lidar']).reshape(3,3),
        np.asarray(projection['t_camera_lidar_m']),projection['fx'],projection['fy'],projection['cx'],projection['cy'],
        w,h,projection['min_camera_depth_m'],projection['max_camera_depth_m'])
    region_ids=result['point_regions'].copy()
    if not len(local) or not cells:
        return ids,scores,status,region_ids,dict(fusion_ms=(perf_counter()-started)*1000,projected_points=0,labeled_points=0,coverage=0.)
    status[selected]=5
    block=c['occlusion_block_px'];bw=(w+block-1)//block
    bins=(uv[:,1]//block)*bw+uv[:,0]//block
    nearest=np.full(((h+block-1)//block)*bw,np.inf);np.minimum.at(nearest,bins,depth)
    visible=depth<=nearest[bins]+c['occlusion_tolerance_m']
    side=2*c['boundary_margin_px']+1
    low=minimum_filter(labels,size=side,mode='constant',cval=UNKNOWN)
    high=maximum_filter(labels,size=side,mode='constant',cval=UNKNOWN)
    interior=(low==high)&(labels!=UNKNOWN)&(minimum_filter(confidence,size=side,mode='constant',cval=0)>=c['image_confidence'])
    eligible=visible&interior[uv[:,1],uv[:,0]]
    local=local[eligible];uv=uv[eligible];cell=inverse[local]
    cls=labels[uv[:,1],uv[:,0]].astype(np.int64);weight=confidence[uv[:,1],uv[:,0]]
    # One image pixel contributes at most once to a cell's vote, independent of point density.
    token=cell*(h*w)+uv[:,1].astype(np.int64)*w+uv[:,0]
    _,unique=np.unique(token,return_index=True)
    hist=np.zeros((cells,class_count),dtype=np.float32)
    np.add.at(hist,(cell[unique],cls[unique]),weight[unique])
    count=np.bincount(cell[unique],minlength=cells)
    total=hist.sum(axis=1);prob=hist/np.maximum(total[:,None],1e-12)
    best=prob.argmax(axis=1);strength=prob.max(axis=1)
    seed=(count>=c['min_support_pixels'])&(strength>=c['vote_purity'])
    edges=result['edges']
    if len(edges):
        a,b=edges.T
        # Strong contradictory image evidence cuts geometry edges before contextual voting.
        edges=edges[~(seed[a]&seed[b]&(best[a]!=best[b]))]
    accumulated=np.zeros_like(prob);degree=np.zeros(cells)
    if len(edges):
        a,b=edges.T
        ab=count[b]>=c['min_support_pixels'];ba=count[a]>=c['min_support_pixels']
        np.add.at(accumulated,a[ab],prob[b[ab]]);np.add.at(degree,a[ab],1)
        np.add.at(accumulated,b[ba],prob[a[ba]]);np.add.at(degree,b[ba],1)
    context=accumulated/np.maximum(degree[:,None],1)
    mixed=(prob+c['context_weight']*context)/(1+c['context_weight']*(degree>0)[:,None])
    winner=mixed.argmax(axis=1);purity=mixed.max(axis=1)
    # Confident visual seeds are not overwritten by neighborhood smoothing.
    winner[seed]=best[seed];purity[seed]=strength[seed]
    supported=(count>=c['min_support_pixels'])&(purity>=c['vote_purity'])
    if len(edges):
        a,b=edges.T
        same=(supported[a]&supported[b]&(winner[a]==winner[b]))|(~supported[a]&~supported[b])
        edges=edges[same]
    fused_regions=components(cells,edges);region_ids[selected]=fused_regions[inverse]
    status[selected[local]]=4
    accept=supported[cell]&(cls==winner[cell]);out=selected[local[accept]]
    ids[out]=cls[accept];scores[out]=np.minimum(weight[accept],purity[cell[accept]])
    status[out]=3
    report=dict(fusion_ms=(perf_counter()-started)*1000,projected_points=len(depth),
        visible_interior_points=len(local),support_pixels=len(unique),labeled_points=len(out),
        coverage=float(len(out)/max(len(selected),1)),fused_regions=int(fused_regions.max()) if cells else 0,
        semantics='camera labels with geometry/context consistency; nominal uncompensated projection',
        occlusion='coarse projected depth buffer; sparse-cloud occlusion remains uncertain')
    return ids,scores,status,region_ids,report
