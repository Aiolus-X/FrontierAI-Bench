"""Lightweight three-point tangent-plane insertion, independent of PDANS."""
import numpy as np
from scipy.spatial import cKDTree


def predict(x):
    d, idx = cKDTree(x).query(x, k=12)
    local = x[idx] - x[:, None, :]
    frame = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 1:]
    radius = np.median(d[:, 1:4], axis=1) * 0.42
    angle = np.arange(3) * (2 * np.pi / 3)
    directions = np.stack((np.cos(angle), np.sin(angle)))
    offsets = (frame @ directions).transpose(0, 2, 1) * radius[:, None, None]
    return np.concatenate([x, (x[:, None] + offsets).reshape(-1, 3)])


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/prepared/inputs"))
    parser.add_argument("--result-dir", type=Path, default=Path("result"))
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("*.xyz"))
    if not paths:
        parser.error("No inputs. Run data/prepare.py first.")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        output = args.result_dir / path.name
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        np.savetxt(output, predict(np.loadtxt(path)), fmt="%.10f")
