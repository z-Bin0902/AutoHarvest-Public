"""Check injection location, matched capacity, prior gate, empty measurements and gradients."""
import torch
from torch.nn import functional as F

from models import FusionNet
from paired_model import PairedNet
from study import BASE, SEEDS, read


def projection_equivalence(model, batch):
    # In double precision, independently reproduce the first pre-norm activation by
    # concatenating all seven input channels and their corresponding convolution kernels.
    rgb = (batch["rgb"].permute(0, 3, 1, 2) - model.current.mean) / model.current.std
    lidar = batch["geometry"].double().cpu()
    rgb = rgb.double().cpu()
    projection = model.current.backbone.encoder.patch_embeddings[0].proj
    color, radar = projection.weight.double().cpu(), model.radar[0].weight.double().cpu()
    bias = projection.bias.double().cpu()
    joined = F.conv2d(torch.cat((rgb,lidar),1), torch.cat((color,radar),1), bias, stride=4, padding=3)
    separate = F.conv2d(rgb,color,bias,stride=4,padding=3) + F.conv2d(lidar,radar,stride=4,padding=3)
    error = float((joined-separate).abs().max())
    assert error < 1e-10, error
    return error


def check_seed(seed, batch):
    base = PairedNet("A", seed).cuda().eval()
    zero = dict(batch, geometry=torch.zeros_like(batch["geometry"]))
    ref_hash = base.current.common_initialization()
    assert ref_hash == read(BASE / "rgb" / f"seed_{seed}" / "run.json")["initial_common"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ref_output = base(batch)
        rgb = (batch["rgb"].permute(0,3,1,2) - base.current.mean) / base.current.std
        reference = base.current.backbone(rgb, output_hidden_states=True, return_dict=True).hidden_states
    result = dict(shared=ref_hash, gate=base.gate_initialization(), checks={})
    for arm in ("F", "M"):
        model = FusionNet(arm,seed).cuda().eval()
        assert model.current.common_initialization() == result["shared"]
        assert model.gate_initialization() == result["gate"]
        radar_params = list(model.radar.parameters())
        assert not {id(p) for p in radar_params} & {id(p) for p in model.current.backbone.parameters()}
        extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
        assert extra == sum(p.numel() for p in radar_params) == 6272
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(batch)
            assert torch.equal(out, ref_output)
            # A label-free scalar verifies that stage attachment permits the first
            # optimizer step to learn the zero-initialized radar projection.
            g = torch.autograd.grad(out[:,0,100:240,70:330].mean(), model.radar[-1].weight)[0]
        gradnorm = float(g.float().norm())
        assert torch.isfinite(g).all() and gradnorm > 0
        with torch.no_grad():
            # Probe a reproducible, nonzero path on an expendable model. No probe
            # parameter values are saved to a checkpoint or shared with any fit run.
            w = model.radar[-1].weight
            probe = torch.arange(w.numel(), device=w.device, dtype=w.dtype).reshape_as(w)
            w.copy_(0.18*torch.sin(0.193*probe))
            fusion_error = projection_equivalence(model,batch) if arm == "F" else None
            with torch.autocast("cuda",dtype=torch.float16):
                zfeatures = model.encode(zero["rgb"],zero["geometry"])
                z = model(zero)
                h = model.encode(batch["rgb"],batch["geometry"])
                y = model(batch)
            assert torch.equal(z,ref_output) and all(torch.equal(a,b) for a,b in zip(zfeatures,reference))
            limits = [float((a-b).abs().max()) for a,b in zip(h,reference)]
            assert all(torch.isfinite(t).all() for t in h) and torch.isfinite(y).all()
            assert [v > 0 for v in limits] == ([True]*4 if arm == "F" else [False,False,True,True]), limits
            assert not torch.equal(y,ref_output)
        result["checks"][arm] = dict(radar_param_count=extra, initial_output_equal_A=True,
                                     all_empty_radar_equal_A_after_nonzero_probe=True,
                                     feature_shapes=[list(x.shape[1:]) for x in h],
                                     max_feature_change_with_nonzero_projection=limits,
                                     first_projection_gradient_l2=gradnorm, seven_channel_algebra_max_error=fusion_error)
    return result


def check_models():
    from input_data import FusionFrames
    import numpy as np
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(2)
    results = {}
    for seed in SEEDS:
        # Southern RGB and measured radar only. Exercise both states of the history gate.
        frames = FusionFrames("validation",seed,"M",supervision=False)
        has = frames.inputs["has_history"].cpu().numpy()
        ids = np.array([np.flatnonzero(has)[0],np.flatnonzero(~has)[0]],dtype=np.int64)
        batch = frames.batch(ids)
        assert batch["geometry"].shape == (2,4,320,416) and batch["geometry"].abs().sum() > 0
        results[str(seed)] = check_seed(seed,batch)
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(check_models(), indent=2))
