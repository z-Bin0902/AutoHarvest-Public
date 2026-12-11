"""Fixed RandLA-Net weights, CPU neighborhoods and CUDA network inference."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .preprocess import select_input, voxelize, patch_indices, network_inputs
from .points import UNKNOWN


class Predictor:
    def __init__(self, model_path, geometry, device="cuda", max_patches=4,
                 confidence_threshold=0.0, seed=0):
        path = Path(model_path).expanduser().resolve()
        config = json.loads((path/"config.json").read_text())
        manifest = json.loads((path/"download_manifest.json").read_text())
        for filename in ("model.pth", "config.json"):
            expected = manifest["deployed_files"][filename]
            if hashlib.sha256((path/filename).read_bytes()).hexdigest() != expected:
                raise ValueError("model/config SHA256 mismatch: "+filename)
        if config["architecture"] != "Open3D-ML-RandLANet" or config["in_channels"] != 3:
            raise ValueError("requires the XYZ Open3D-ML RandLA-Net architecture")
        if config["sub_sampling_ratio"] != [4,4,4,4] or config["num_layers"] != 4:
            raise ValueError("unsupported RandLA hierarchy")
        if not 1024 <= config["num_points"] <= 131072 or config["num_points"] % 256:
            raise ValueError("num_points must be a multiple of 256 in [1024,131072]")
        if config["num_neighbors"] != 16 or config["recenter_dims"] != [0,1]:
            raise ValueError("unsupported model neighborhood/recentering contract")
        if not 1 <= max_patches <= 16 or not 0 <= confidence_threshold <= 1 or not np.isfinite(confidence_threshold):
            raise ValueError("invalid patch budget or confidence threshold")
        if not 0 < config["num_classes"] < UNKNOWN or len(config["class_names"]) != config["num_classes"]:
            raise ValueError("class table does not match model")
        if np.asarray(config["palette_rgb"]).shape != (config["num_classes"],3):
            raise ValueError("palette does not match classes")
        import torch
        from .network import RandLANet
        if device not in ("cuda", "cpu") or (device == "cuda" and not torch.cuda.is_available()):
            raise RuntimeError("selected device unavailable; use the verified GPU Python")
        torch.set_num_threads(2)
        model = RandLANet(config, device=device)
        checkpoint = torch.load(path/"model.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model = model.to(device).eval()
        self.torch, self.device, self.config, self.geometry = torch, device, config, geometry
        self.max_patches, self.threshold, self.seed = max_patches, confidence_threshold, seed
        self.palette = np.asarray(config["palette_rgb"], dtype=np.uint8)
        self.info = dict(model_path=str(path), architecture=config["architecture"],
            class_names=config["class_names"], palette_rgb=config["palette_rgb"],
            unknown_id=UNKNOWN, confidence="uncalibrated maximum softmax",
            inputs="XYZ only in original lidar frame; no intensity, camera, GNSS or IMU",
            output="all original records in source order; source header preserved",
            preprocessing="6cm voxel centroids, XY mean recenter, exact CPU KNN; bounded deterministic patches",
            num_points=config["num_points"], grid_size=config["grid_size"],
            max_patches=max_patches, seed=seed, device=device, threshold=confidence_threshold,
            geometry=geometry, provenance=manifest,
            limitation="SemanticKITTI baseline; W1G/agricultural accuracy unvalidated; no motion deskew")

    def predict(self, xyz):
        started = perf_counter(); xyz = np.asarray(xyz)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) > 250000:
            raise ValueError("expected Nx3 points, at most 250000 per scan")
        labels = np.full(len(xyz), UNKNOWN, dtype=np.uint16)
        confidence = np.zeros(len(xyz), dtype=np.float32)
        status = np.zeros(len(xyz), dtype=np.uint8)
        keep, machine = select_input(xyz, self.geometry)
        status[machine] = 2; status[keep] = 3
        report = dict(source_points=len(xyz), retained_points=int(keep.sum()),
                      self_filtered_points=int(machine.sum()), patches=0, voxel_points=0,
                      covered_points=0, labeled_points=0, coverage=0.0)
        if keep.any():
            points, inverse = voxelize(xyz[keep], self.config["grid_size"])
            totals = np.zeros((len(points), self.config["num_classes"]), dtype=np.float32)
            counts = np.zeros(len(points), dtype=np.int32)
            rng = np.random.default_rng(self.seed)
            for _ in range(self.max_patches):
                selected = patch_indices(points, counts > 0, self.config["num_points"], rng)
                if selected is None: break
                arrays = network_inputs(points[selected], self.config["sub_sampling_ratio"], self.config["num_neighbors"])
                batch = {k: [self.torch.from_numpy(a[None]) for a in v] if isinstance(v,list)
                         else self.torch.from_numpy(v[None]) for k,v in arrays.items()}
                with self.torch.inference_mode():
                    logits = self.model(batch)
                    probs = logits.softmax(-1)[0].cpu().numpy()
                if not np.isfinite(probs).all(): raise RuntimeError("nonfinite model output")
                np.add.at(totals, selected, probs); np.add.at(counts, selected, 1)
                report["patches"] += 1
            known = counts > 0
            totals[known] /= counts[known,None]
            voxel_ids = totals.argmax(axis=1).astype(np.uint16)
            scores = totals.max(axis=1)
            indices = np.flatnonzero(keep)
            covered = known[inverse]
            accepted = covered & (scores[inverse] >= self.threshold)
            confidence[indices[covered]] = scores[inverse[covered]]
            labels[indices[accepted]] = voxel_ids[inverse[accepted]]
            status[indices[covered]] = 4; status[indices[accepted]] = 1
            report.update(voxel_points=len(points), covered_points=int(covered.sum()),
                          labeled_points=int(accepted.sum()), coverage=float(covered.mean()))
        report["processing_ms"] = (perf_counter()-started)*1000
        return labels, confidence, status, report
