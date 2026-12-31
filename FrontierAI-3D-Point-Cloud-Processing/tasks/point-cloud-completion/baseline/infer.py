"""Generate PCN predictions using the test inputs only."""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(os.getenv("PCN_TASK", Path(__file__).resolve().parents[1]))))
from data.pcn import N_IN, N_OUT, PREPARED, REPO, TASK, categories, load_points, objects, validate


def mirror(partial):
    # Fill the opposite side of the canonical object and densify by local interpolation.
    xyz = partial[np.any(partial != 0, axis=1)]
    if len(xyz) < 2:
        raise ValueError("too few visible points")
    neighbors = cKDTree(xyz).query(xyz, k=min(4, len(xyz)))[1][:, 1:]
    midpoints = (xyz[:, None] + xyz[neighbors]) * 0.5
    visible = np.concatenate([xyz, midpoints.reshape(-1, 3)])
    both = np.concatenate([visible, visible * np.array([1, 1, -1], dtype=np.float32)])
    return both[np.arange(N_OUT) % len(both)]


def hyper_model(checkpoint, save_to=None):
    import torch
    import yaml
    from easydict import EasyDict

    sys.path.insert(0, str(REPO))
    from models import build_model_from_cfg

    config = yaml.safe_load((REPO / "cfgs/PCN_models/Hyper_PCN.yaml").read_text())
    model = build_model_from_cfg(EasyDict(config["model"]))
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in bundle["base_model"].items()}
    model.load_state_dict(state, strict=True)
    if save_to is not None:
        torch.save({"base_model": model.state_dict(), "epoch": bundle.get("epoch")}, save_to)
    model.cuda().eval()

    @torch.inference_mode()
    def predict(partial):
        batch = torch.from_numpy(partial.copy()).unsqueeze(0).cuda()
        return model(batch)[-1][0].detach().cpu().numpy().astype(np.float32)

    return predict


def export(predict, inputs, result, ids):
    root = result / "predictions"
    if root.exists():
        raise FileExistsError(f"Use a fresh output directory, found {root}")
    for taxonomy, mid in ids:
        rel = Path(taxonomy) / f"{mid}.npy"
        partial = load_points(inputs / rel, N_IN)
        prediction = validate(predict(partial), N_OUT, rel)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, prediction, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", action="store_true", help="CPU geometry baseline")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=PREPARED)
    parser.add_argument("--result-dir", type=Path, default=TASK / "result")
    parser.add_argument("--input", type=Path, help="predict just one prepared .npy")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("supply --input and --output together")
    if args.mirror and args.checkpoint:
        parser.error("--mirror does not take a checkpoint")
    out = args.result_dir
    if not args.input:
        if any((out / name).exists() for name in ("predictions", "model.pt", "infer.py")):
            parser.error("use a fresh --result-dir")
        out.mkdir(parents=True, exist_ok=True)
    if args.mirror:
        predict = mirror
    else:
        checkpoint = args.checkpoint or Path(__file__).resolve().with_name("model.pt")
        predict = hyper_model(checkpoint, None if args.input else out / "model.pt")
    if args.input:
        pred = predict(load_points(args.input, N_IN))
        np.save(args.output, validate(pred, N_OUT, args.input), allow_pickle=False)
    else:
        ids = objects(categories(args.data_dir / "PCN.json"))
        export(predict, args.data_dir / "inputs", out, ids)
        shutil.copyfile(__file__, out / "infer.py")
        print(f"Wrote {len(ids)} predictions to {out}")


if __name__ == "__main__":
    main()
