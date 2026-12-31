"""Single-cloud inference with the exported model. Never reads reference data."""
import argparse
from pathlib import Path
import numpy as np


def load_model(checkpoint, upstream):
    import os
    import sys
    import pytorch_lightning as pl
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    from models.denoiseCD import DenoiseNetCD
    pl.seed_everything(2024, workers=True)
    return DenoiseNetCD.load_from_checkpoint(str(checkpoint), map_location="cpu").cuda().eval()


def predict(model, path, destination):
    import torch
    from utils.transforms import NormalizeUnitSphere
    points = np.loadtxt(path, dtype=np.float32)
    if points.shape not in {(10000, 3), (50000, 3)}:
        raise ValueError("Expected 10000 or 50000 XYZ points")
    with torch.no_grad():
        x = torch.from_numpy(points).cuda()
        cloud, center, scale = NormalizeUnitSphere.normalize(x)
        for _ in range(2):
            cloud = model.patch_based_denoise(cloud, patch_size=1000, seed_k=6, seed_k_alpha=10)
        prediction = (cloud * scale + center).cpu().numpy()
        if prediction.shape != tuple(x.shape) or not np.isfinite(prediction).all():
            raise ValueError(path.name)
        with destination.open("x") as stream:
            np.savetxt(stream, prediction, fmt="%.10f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("model.pt"))
    args = parser.parse_args()
    path, output = args.input.resolve(), args.output.resolve()
    model = load_model(args.checkpoint.resolve(), args.upstream.resolve())
    predict(model, path, output)
