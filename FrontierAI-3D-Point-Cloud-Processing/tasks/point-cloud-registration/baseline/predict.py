"""Export source-to-target transforms from a label-free public pair list."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=16)
def points(path):
    if not path.is_file():
        path = path.parent / "fragments" / path.name
    if path.suffix == ".npy":
        raw = np.load(path, allow_pickle=False)
    else:
        # Original PARE-Net fragments contain numpy arrays serialized using torch.
        # As in the upstream loader, use this path only for trusted data.
        import torch
        raw = torch.load(path, map_location="cpu", weights_only=False)
    xyz = np.asarray(raw, dtype=np.float32)
    if xyz.ndim != 2 or min(xyz.shape) < 3 or not np.isfinite(xyz[:, :3]).all():
        raise ValueError(f"Invalid point cloud: {path}")
    return np.ascontiguousarray(xyz[:, :3])


def trimmed_icp(source, target):
    """Small CPU reference for near-aligned data. Never receives ground truth."""
    a, b = [np.asarray(x, dtype=float) for x in (source, target)]
    pose = np.eye(4)
    pose[:3, 3] = b.mean(axis=0) - a.mean(axis=0)
    tree = cKDTree(b)
    best = np.inf
    for _ in range(35):
        residual, idx = tree.query(a @ pose[:3, :3].T + pose[:3, 3])
        use = np.argsort(residual)[:max(3, int(0.85 * len(a)))]
        error = float(residual[use].mean())
        if best - error <= 1e-9:
            break
        best = error
        left, right = a[use], b[idx[use]]
        x, y = left.mean(axis=0), right.mean(axis=0)
        u, _, vh = np.linalg.svd((left - x).T @ (right - y))
        if np.linalg.det(vh.T @ u.T) < 0:
            vh[-1] *= -1
        pose[:3, :3] = vh.T @ u.T
        pose[:3, 3] = y - pose[:3, :3] @ x
    return pose


def export(data_root, result, predict, reset=None):
    groups = json.loads((data_root / "pairs.json").read_text())
    ids, matrices = [], []
    for benchmark in ("3DMatch", "3DLoMatch"):
        if reset is not None:
            reset()
        for row in groups[benchmark]:
            if set(row) != {"id", "source", "target"}:
                raise ValueError("Unexpected test metadata")
            a, b = [points(data_root / "data" / row[k]) for k in ("source", "target")]
            matrices.append(predict(a, b))
            ids.append(row["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate test pair")
    result.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=result) as tmp:
        path = Path(tmp) / "registration.npz"
        np.savez(path, ids=np.array(ids), transforms=np.stack(matrices))
        path.replace(result / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "r2")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-icp", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--r2-dir", type=Path, default=ROOT / "env" / "R2")
    args = parser.parse_args()
    if args.cpu_icp:
        export(args.data_root, args.result_dir, trimmed_icp)
    else:
        from r2_adapter import Predictor
        model = Predictor(args.r2_dir, args.checkpoint)
        export(args.data_root, args.result_dir, model, model.reset)
        import shutil
        import torch
        state = {k: v.detach().cpu() for k, v in model.model.state_dict().items()}
        torch.save(state, args.result_dir / "model.pt")
        for name in ("infer.py", "predict.py", "r2_adapter.py"):
            shutil.copy2(Path(__file__).with_name(name), args.result_dir / name)
