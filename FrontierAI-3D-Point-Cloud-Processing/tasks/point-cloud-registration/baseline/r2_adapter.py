"""Single-pair inference adapter for the upstream R² retrained indoor configuration."""
import sys

import numpy as np
import torch


class Predictor:
    def __init__(self, repo, checkpoint):
        sys.path.insert(0, str(repo.resolve()))
        from r2.config import load_config
        from r2.engines import eval_3dmatch
        from r2.models import R2

        if not torch.cuda.is_available():
            raise RuntimeError("R² requires CUDA. Run bash smoke.sh for the offline CPU test.")
        self.engine = eval_3dmatch
        path = repo / "configs" / "r2_3dmatch_retrained.py"
        self.cfg = load_config(str(path.resolve()), model_cls=R2)
        self.model, _ = self.engine.load_model(str(checkpoint), self.cfg, torch.device("cuda"))
        self.model.fps_n = 1500
        if self.model.voxel_coordinate_space != "normalized" or self.cfg["loss"]["lambda_union_angle"] != 10:
            raise ValueError("Expected the retrained 3DMatch configuration")

    def reset(self):
        self.engine.configure_runtime(self.cfg["runtime"])

    @torch.inference_mode()
    def __call__(self, src, tgt):
        # The larger fragment sets the normalization scale and reference flag.
        center = (src.mean(axis=0) + tgt.mean(axis=0)) * 0.5
        src_ref = len(src) >= len(tgt)
        ref = (src if src_ref else tgt) - center
        unit = float(np.ptp(ref, axis=0).max() + 1e-6)
        xyz = torch.as_tensor((np.vstack((src, tgt)) - center) / unit, device="cuda")
        offsets = torch.tensor([len(src), len(src) + len(tgt)], device="cuda")
        selected, offsets = self.engine.voxel_sample(
            xyz, offsets, self.cfg["data"]["pre_downsample_voxel_size"]
        )
        from_src = selected < len(src)
        scale = xyz.new_tensor([unit])
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            anchors = self.model(
                P_all=xyz[selected], offset_view=offsets, offset_sample=offsets[-1:],
                center_flag=(from_src == src_ref).long(), sample_id=torch.zeros_like(selected),
                scale=scale,
            )
        origin = from_src[anchors["idx_ds"]]
        metric = anchors["P_ds"] * scale + xyz.new_tensor(center)
        predicted = anchors["pred_all"].float()
        ends = anchors["offset_view_ds"]
        pose, _ = self.engine.register(
            metric[origin], metric[~origin], predicted[origin], predicted[~origin],
            ends[:1], ends[1:] - ends[:1],
        )
        return pose[0].cpu().numpy()
