"""Check projection, the neighborhood estimator, RGB initialization, and learnable inputs."""
import numpy as np
import torch

from pixel_spec import (ARMS, BASE, DATASET, OUT, SEEDS, SPEC, contract, digest, estimate_path,
                        folder, manifest, raster_path, read, save_json, utc)
from pixel_model import PixelFrames, PixelNet, joined_channels
from semantic_model import FourClassNet
from train_semantic import weighted_sum

def from_original(frame_dir):
    with np.load(frame_dir/'fusion.npz',allow_pickle=False) as f:
        uv = f['uv'].astype(np.float64)
        zc = f['depth_m'].astype(np.float32).reshape(-1)
        h = f['xyz'][:,2].astype(np.float32)
        intensity = f['intensity'].astype(np.float32).reshape(-1)
        source = f['source_index'].reshape(-1)
    xy = np.floor((uv+.5)*[416/1624,318/1240]).astype(np.int64)
    xy[:,1] += 1
    keep = np.flatnonzero((xy[:,0]>=0)&(xy[:,0]<416)&(xy[:,1]>=1)&(xy[:,1]<319)&(zc>0)
                          & np.isfinite(zc)&np.isfinite(h)&np.isfinite(intensity))
    pixel = 416*xy[keep,1]+xy[keep,0]
    order = np.lexsort((source[keep],zc[keep],pixel))
    keys = pixel[order]
    distinct = np.r_[True,np.diff(keys)!=0]
    chosen = keep[order[distinct]]
    grid = np.zeros((320,416,3),np.float16)
    grid[xy[chosen,1],xy[chosen,0]] = np.column_stack((np.clip(zc[chosen]/50.,0.,1.),
        (np.clip(h[chosen],-5.,5.)+5.)/10.,np.clip(np.log1p(np.maximum(intensity[chosen],0.))/np.log(257.),0.,1.)))
    return grid

def audit_estimates(raster,fill):
    depth=raster[:,:,0]
    assert not fill[depth>0].any() and not fill[[0,-1]].any()
    rng=np.random.default_rng(2411)
    checks=0
    for select in ((depth>0),(fill>0),((fill==0)&(depth==0))):
        ys,xs=np.nonzero(select)
        for i in rng.choice(len(ys),min(200,len(ys)),replace=False):
            y,x=int(ys[i]),int(xs[i])
            candidates=[]
            if 1<=y<=318 and depth[y,x]==0:
                for v in range(max(1,y-3),min(318,y+3)+1):
                    for u in range(max(0,x-3),min(415,x+3)+1):
                        d2=(v-y)**2+(u-x)**2
                        z=float(depth[v,u])*50.
                        if 0<d2<=9 and 0<z<49.9:
                            candidates.append((d2,v-y,u-x,z))
            expected=0.
            if len(candidates)>=2:
                values=[c[3] for c in candidates]
                if max(values)-min(values)<=.5:
                    expected=min(candidates)[3]/50.
            assert float(fill[y,x]) == expected,(x,y,fill[y,x],expected)
            checks+=1
    return checks

def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    protocol,lock=contract()
    release=(DATASET/protocol['data']['sample_root']).resolve()
    cache=read(OUT/'cache_complete.json')
    assert cache['aggregate_sha256']==digest(OUT/'cache_index.json')
    all_rows={k:manifest(k,protocol,lock) for k in ('train','validation','test')}
    for key in ('sample_id','session','family','camera_stamp_ns','lidar_stamp_ns'):
        groups=[{r[key] for r in rows} for rows in all_rows.values()]
        assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
    spot=[]
    for role in ('train','validation'):
        rows=all_rows[role]
        for i in (0,len(rows)//2,len(rows)-1):
            row=rows[i]
            raw=from_original(release/row['frame_dir'])
            raster=np.load(raster_path(row),allow_pickle=False)
            assert np.array_equal(raw,raster)
            checked=audit_estimates(raster,np.load(estimate_path(row),allow_pickle=False))
            spot.append({'sample':row['sample_id'],'role':role,'audited_pixels':checked})
    frames=PixelFrames('validation','local_fill',protocol,lock)
    batch=frames.batch(np.array([0,frames.size//2]))
    empty=dict(batch)
    empty.pop('estimate')
    weights=torch.tensor(protocol['objective']['class_weights'],device='cuda')
    controls={}
    for seed in SEEDS:
        recorded=read(folder('rgb',seed)/'complete.json')
        assert recorded['epochs']==80 and recorded['updates']==13360
        assert recorded['best_sha256']==digest(folder('rgb',seed)/'best_validation.pt')
        plain=FourClassNet('rgb',seed,protocol).cuda().eval()
        model=PixelNet('local_fill',seed,protocol).cuda().eval()
        assert plain.common_initialization()==model.common_initialization()==recorded['initial_common']
        key='backbone.encoder.patch_embeddings.0.proj.weight'
        for name,value in model.state_dict().items():
            expected=plain.state_dict()[name]
            if name==key:
                assert torch.count_nonzero(value[:,3:])==0
                value=value[:,:3]
            assert torch.equal(value,expected),name
        data=joined_channels(batch,model.mean,model.std)
        nodata=joined_channels(empty,model.mean,model.std)
        assert torch.equal(data[:,:7],nodata[:,:7]) and not torch.count_nonzero(nodata[:,7])
        assert torch.equal(data[:,6].bool(),data[:,3]>0)
        assert not torch.any((data[:,7]>0)&(data[:,6]>0)) and torch.any(data[:,7]>0)
        with torch.no_grad():
            a,b=plain(batch),model(batch)
            drift=(a-b).abs().max().item()
            torch.testing.assert_close(b,a,rtol=.001,atol=.0005)
            assert torch.equal(b,model(empty))
        gradients={}
        for label,inp in [('measured',empty),('local_fill',batch)]:
            model.zero_grad(set_to_none=True)
            loss=weighted_sum(model(inp),inp['sem'],weights)/frames.class_mass[[0,frames.size//2]].sum()
            loss.backward()
            grad=model.backbone.encoder.patch_embeddings[0].proj.weight.grad.abs().sum((0,2,3)).cpu().tolist()
            assert all(np.isfinite(grad)) and all(x>0 for x in grad[:7])
            assert (grad[7]>0)==(label=='local_fill')
            gradients[label]=grad
        controls[str(seed)]={'initial_common':recorded['initial_common'],'max_float32_logit_drift':drift,
                             'first_layer_channel_gradient_l1':gradients}
        del plain,model,data,nodata
    save_json(OUT/'preflight.json',{'utc':utc(),'cache':cache['aggregate_sha256'],'geometry_checks':spot,
                                    'rgb_control':controls,'split':{k:len(v) for k,v in all_rows.items()}})
    print('Verified measured pixels, estimates, exact RGB weights and nonzero sensor gradients',flush=True)

if __name__=='__main__':
    main()
