"""Check native samples, vertical height invariance, equal initial predictions and parameter count."""
import numpy as np
import torch
from common3d import BASE, HERE, SEEDS, H, W, K, digest, read, save
from point_data import PointFrames, prepare_fills
from point_net import PointNet, ReferenceNet
from fusion_data import epoch_draws, P
from study import arr_hash
from prepare_points import describe

def tilted_patch():
    xy = np.stack(np.meshgrid(np.linspace(-.4,.4,5),np.linspace(-.4,.4,5)),axis=-1).reshape(-1,2)
    z = .35*xy[:,0]-.15*xy[:,1]
    v = np.column_stack((xy,z))
    idx = np.array([12])
    nn = np.argsort(np.linalg.norm(v-v[idx],axis=1))[None,:]
    keep = np.ones_like(nn,dtype=bool)
    scan = np.repeat(np.arange(5),5)
    def extract(xyz):
        return describe(xyz,idx,nn,keep,scan,np.linalg.norm(v,axis=1),np.ones(25))
    region, edges, plane, _ = extract(v)
    raised, re, _, _ = extract(v+np.array([0,0,3.]))
    np.testing.assert_allclose(region,raised,atol=2e-6)
    np.testing.assert_allclose(edges,re,atol=2e-6)
    assert plane[0] and region[0,2]>.1 and abs(edges[0,:,5]).max()<1e-5
    uneven=v.copy()
    uneven[:,2]+=.075*np.where(np.arange(25)%2,1,-1)
    _, unequal, _, _ = extract(uneven)
    assert abs(unequal[0,:,5]).max()>.04
    return dict(slope_height_p90_p10_m=float(region[0,2]), planar_detrended_max_m=float(abs(edges[0,:,5]).max()),
                uneven_detrended_max_m=float(abs(unequal[0,:,5]).max()),shift_m=3)

def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    shift=tilted_patch()
    roles={}
    for role in ("train","validation"):
        info=read(HERE/(role+"_inputs.json"))
        base=read(BASE/"几何输入核验.json")["splits"][role]
        assert info["points"]==base["totals"]["measured"] and info["frames"]==base["frames"]
        roles[role]={k:info[k] for k in ("frames","points","true_edges","valid_regions","checked_shift_anchors")}
        roles[role]["input_sha256"]=digest(HERE/(role+"_inputs.json"))
    results={}
    idx=np.array([0,124,369])
    base_array=np.load(BASE/"validation_geometry.npy",mmap_mode="r")
    old_geo=torch.from_numpy(base_array[idx]).cuda()
    for seed in SEEDS:
        frames=PointFrames("validation",seed,"M")
        new_batch=frames.batch(idx)
        geo=new_batch["geometry"]
        for j,frame_idx in enumerate(idx):
            n=int(frames.point_counts[frame_idx])
            flat=geo.pixels[j,:n].long()
            native=old_geo[j,:25].flatten(1)[:,flat].T
            assert torch.equal(geo.centers[j,:n,:25],native)
            assert int(old_geo[j,3].sum(dtype=torch.float32))==n
            assert torch.all(geo.edges[j,:n,:,7].sum(1)<=K)
        assert torch.equal(geo.fills,prepare_fills(old_geo))
        for raw_depth, raw_mask, dest_depth, dest_mask in ((25,26,0,1),(28,29,3,4)):
            src=old_geo[:,raw_depth].float()*10
            mass=old_geo[:,raw_mask].float().sum(dim=(-2,-1))
            torch.testing.assert_close(4*geo.fills[:,dest_mask].float().sum(dim=(-2,-1)),mass,atol=0,rtol=0)
            recovered=4*(50*geo.fills[:,dest_depth].float()*geo.fills[:,dest_mask].float()).sum(dim=(-2,-1))
            torch.testing.assert_close(recovered,src.sum(dim=(-2,-1)),atol=.1,rtol=5e-4)
        ref=ReferenceNet("M",seed).cuda().eval()
        new=PointNet("M",seed).cuda().eval()
        assert all(torch.equal(v,ref.state_dict()[key]) for key,v in new.state_dict().items() if not key.startswith("radar."))
        base_batch=dict(new_batch,geometry=old_geo)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            old_output=ref(base_batch)
            new_output=new(new_batch)
        assert torch.equal(old_output,new_output)
        assert sum(v.numel() for v in ref.parameters())==sum(v.numel() for v in new.parameters())==3411925
        old_training=read(BASE/"runs"/"M"/f"seed_{seed}"/"history.json")["epochs"]
        for ep,old in enumerate(old_training,1):
            order,aug=epoch_draws(seed,ep,1361,P)
            assert arr_hash(order)==old["order_sha256"] and arr_hash(aug)==old["augmentation_sha256"]
        results[str(seed)]=dict(shared_weights_identical=True,initial_logits_identical=True,
            total_trainable_parameters=3411925,point_trainable_parameters=50176,
            identical_order_and_augmentation_epochs=len(old_training),
            batch_input_sha256={k:arr_hash(new_batch[k].cpu().numpy()) for k in ("rgb","history_logits","sem","has_history")})
        del new,ref,frames,new_batch,base_batch,geo
        torch.cuda.empty_cache()
    save(HERE/"入网与等价核验.json",dict(roles=roles,seeds=results,synthetic_surface=shift,
        reference_input_proof=digest(BASE/"训练输入核验.json")))
    print(roles,results,flush=True)

if __name__=="__main__":
    main()
