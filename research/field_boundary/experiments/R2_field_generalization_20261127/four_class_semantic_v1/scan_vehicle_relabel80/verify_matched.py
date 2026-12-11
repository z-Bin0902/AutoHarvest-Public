"""Check the exact trained front branch and the parameter-matched middle branch before its first optimizer step."""
import numpy as np
import torch
from paths import HERE,SEEDS,digest,pixel_sha,read,save
from fusion_data import Frames
from fusion_network import FusionNet as ArchivedFront
from matched_network import FusionNet

def main():
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    checks={};frames=Frames("validation",2411,"F")
    batch=frames.batch(np.array([0,124,369]))
    h=pixel_sha(batch["geometry"].cpu().numpy()); prior=read(HERE/"训练输入核验.json")
    assert prior["hooks"]["validationF"]["radar_input"]==h==prior["hooks"]["validationM"]["radar_input"]
    for seed in SEEDS:
        orig=ArchivedFront("F",seed); front=FusionNet("F",seed); mid=FusionNet("M",seed)
        assert all(torch.equal(v,orig.state_dict()[k]) for k,v in front.state_dict().items())
        assert front.current.common_initialization()==mid.current.common_initialization()
        assert front.gate_initialization()==mid.gate_initialization()
        init=[]; totals=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            for net in (front,mid):
                native=[]
                hk=net.radar[0].register_forward_pre_hook(lambda m,a:native.append(pixel_sha(a[0].half().cpu().numpy())))
                init.append(net.cuda().eval()(batch).float().cpu())
                hk.remove()
                totals.append(sum(v.numel() for v in net.parameters()))
                assert native==[h]
        assert torch.equal(init[0],init[1]) and totals[0]==totals[1]
        checks[str(seed)]=dict(total_parameters=totals[0],radar_parameters=50176,front_state_identical=True,
                               initial_prediction_identical=True,actual_geometry_sha256=h)
        del orig,front,mid,init
    save(HERE/"参数配平核验.json",dict(seeds=checks,front_south_inputs_unchanged=True,
         base_proof=digest(HERE/"训练输入核验.json"),radar_widths=dict(front=[32,32],middle=[32,4,224,160])))
    print(checks,flush=True)
if __name__=="__main__":main()

