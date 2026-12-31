"""Single-cloud inference with the exported model. Never reads reference data."""
import argparse
from pathlib import Path
import numpy as np


def construct(upstream):
    import json
    import sys
    sys.path[:0] = [str(upstream / "pointnet2"), str(upstream)]
    from util import set_seed, calc_diffusion_hyperparams
    from json_reader import restore_string_to_list_in_a_dict
    from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
    set_seed(42)
    config = restore_string_to_list_in_a_dict(json.loads((upstream / "pointnet2/exp_configs/PU1K.json").read_text()))
    diffusion = calc_diffusion_hyperparams(**config["diffusion_config"])
    diffusion = {key: x if key == "T" else x.cuda() for key, x in diffusion.items()}
    model = PointNet2CloudCondition(config["pointnet_config"]).cuda()
    return model, config, diffusion


def load_model(checkpoint, upstream):
    import torch
    model, _, diffusion = construct(upstream)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return model.eval(), diffusion


def predict(bundle, path, destination):
    import torch
    from util import sampling_ddim
    model, diffusion = bundle
    points = np.loadtxt(path, dtype=np.float32)
    if points.shape != (2048, 3):
        raise ValueError("Expected 2048 XYZ points")
    with torch.no_grad():
        x = torch.from_numpy(points).unsqueeze(0).cuda()
        model.reset_cond_features()
        y, _, _ = sampling_ddim(model, (1, 8192, 3), diffusion, label=3,
                                condition=x, R=4, gamma=0.5, step=30)
        prediction = y[0].cpu().numpy()
        if prediction.shape != (8192, 3) or not np.isfinite(prediction).all():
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
