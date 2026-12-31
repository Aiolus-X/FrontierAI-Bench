"""Lightweight local PCA projection, independent of ASDN."""
import numpy as np
from scipy.spatial import cKDTree


def predict(x):
    out = x.copy()
    for _ in range(2):
        tree = cKDTree(out)
        updated = []
        for start in range(0, len(out), 4096):
            p = out[start:start+4096]
            local = out[tree.query(p, k=24)[1]]
            centers = local.mean(axis=1)
            d = local - centers[:, None]
            normal = np.linalg.eigh(d.transpose(0, 2, 1) @ d)[1][:, :, 0]
            offset = np.sum((p - centers) * normal, axis=1, keepdims=True)
            updated.append(p - 0.8 * offset * normal)
        out = np.concatenate(updated)
    return out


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
