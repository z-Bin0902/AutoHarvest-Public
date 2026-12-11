"""Learn on real vehicle-frame neighbors before projecting to the shared camera grid."""
import torch
from torch import nn
from torch.nn import functional as F
from common3d import BASE, HERE, H, W, digest
from matched_network import FusionNet as ReferenceNet, signature as reference_signature

class VehicleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(8,24,bias=False), nn.ReLU(),
                                      nn.Linear(24,24,bias=False), nn.ReLU())
        self.center = nn.Linear(32,32,bias=False)
        self.aggregate = nn.Linear(80,32,bias=False)
        self.image = nn.Sequential(nn.Conv2d(40,32,3,stride=2,padding=1,bias=False), nn.GELU(),
                                   nn.Conv2d(32,32,3,stride=2,padding=1,bias=False), nn.GELU(),
                                   nn.Conv2d(32,56,3,stride=2,padding=1,bias=False), nn.GELU(),
                                   nn.Conv2d(56,160,1,bias=False))
        nn.init.zeros_(self.image[-1].weight)

    def encode_points(self, centers, edges):
        encoded = self.edge_mlp(edges)
        # Padding consists entirely of zeros. Both bias-free layers and ReLU map it to zero.
        count = edges[:,:,:,7:8].sum(dim=2).clamp_min(1)
        neighborhood_mean = encoded.sum(dim=2) / count
        neighborhood_max = encoded.amax(dim=2)
        features = torch.cat((F.gelu(self.center(centers)), neighborhood_mean, neighborhood_max),dim=-1)
        return F.gelu(self.aggregate(features))

    def forward(self, geometry):
        centers, edges, pixels, fills = geometry
        point = self.encode_points(centers, edges)
        batch, n, _ = point.shape
        point = torch.cat((point, centers[:,:,3:4]), dim=-1)
        # Each real pixel has exactly one measured representative. Padding has disjoint spare indices.
        grid = point.new_zeros(batch, H*W+n, 33)
        grid.scatter_(1, pixels.long().unsqueeze(-1).expand(-1,-1,33), point)
        grid = grid[:,:H*W].reshape(batch,H,W,33).permute(0,3,1,2)
        half = F.avg_pool2d(grid,2,2)
        occupancy = half[:,32:33]
        measured = half[:,:32] / occupancy.clamp_min(.25)
        return self.image(torch.cat((measured, occupancy, fills),dim=1))

class PointNet(ReferenceNet):
    def __init__(self, method, seed):
        super().__init__(method, seed)
        assert method == "M"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+901)
            self.radar = VehicleEncoder()
        assert sum(p.numel() for p in self.radar.parameters()) == 50176

def signature(method, seed):
    return dict(reference=reference_signature(method,seed),
                geometry={role:digest(HERE/(role+"_inputs.json")) for role in ("train","validation")},
                implementation={p:digest(HERE/p) for p in ("common3d.py","prepare_points.py","point_data.py",
                  "point_net.py","train.py","preflight.py","实验协议.json")},
                verification=digest(HERE/"入网与等价核验.json"))
