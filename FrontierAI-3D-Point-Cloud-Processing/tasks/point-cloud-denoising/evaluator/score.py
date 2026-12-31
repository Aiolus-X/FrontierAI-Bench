"""Score a complete prediction directory. Never import code from the submission."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from geometry import surface

ROOT = Path(__file__).resolve().parents[1]


def xyz(path, n):
    if (path.is_symlink() or not path.is_file() or path.stat().st_size > n * 192):
        raise ValueError(f"Bad prediction file: {path.name}")
    data = np.loadtxt(path, comments=None, ndmin=2)
    if data.shape != (n, 3) or not np.isfinite(data).all() or np.abs(data).max() > 1e6:
        raise ValueError(f"Expected {n} rows of finite XYZ coordinates: {path.name}")
    return data


def validate_files(result, names):
    submitted = {p.name for p in result.iterdir() if p.name not in {".gitkeep", "model.pt", "infer.py"}}
    expected = {s + ".xyz" for s in names}
    if submitted != expected:
        raise ValueError(f"Missing {sorted(expected - submitted)[:4]}, unexpected {sorted(submitted - expected)[:4]}")


def nn_squared(x, y):
    return cKDTree(y).query(x)[0]**2


def metrics(pred, gt, v, f):
    # CD uses the reference cloud's unit sphere (already applied by prepare.py).
    cd = nn_squared(pred, gt).mean() + nn_squared(gt, pred).mean()
    # ASDN uses a separate normalization for point_mesh_face_distance.
    center = (v.max(0) + v.min(0)) / 2
    radius = np.linalg.norm(v - center, axis=1).max()
    if radius <= 0:
        raise ValueError("Empty mesh extent")
    forward, reverse = surface((pred - center) / radius, (v - center) / radius,
                               f, min_area=5e-3, reverse=True)
    return np.array([cd, forward.mean() + reverse.mean()]) * 1e5


def evaluate(result, private, *, ntest=20, sizes=(10000, 50000)):
    cases = json.loads((private / "cases.json").read_text())
    conditions = {(n, sigma): [] for n in sizes for sigma in (10, 20, 25)}
    required = {(i, n, s) for i in range(ntest) for n, s in conditions}
    if (len(cases) != len(required) or {tuple(x) for x in cases.values()} != required or
            set(cases) != {f"{i:04d}" for i in range(len(required))}):
        raise ValueError("Wrong PU-Net test manifest")
    validate_files(result, cases)
    for ident, (i, n, sigma) in sorted(cases.items()):
        pred = xyz(result / f"{ident}.xyz", n)
        with np.load(private / f"{i}_{n}.npz", allow_pickle=False) as ref:
            if ref["gt"].shape != (n, 3):
                raise ValueError("Invalid ground truth")
            conditions[n, sigma].append(metrics(pred, **ref))
    rows = {f"{n}_{s/1000:g}": dict(zip(("CD", "P2M"), np.mean(vals, axis=0)))
            for (n, s), vals in conditions.items()}
    cd, p2m = np.mean([[v["CD"], v["P2M"]] for v in rows.values()], axis=0)
    return {"score": cd, "CD": cd, "P2M": p2m, "groups": rows, "count": len(cases)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--private-dir", type=Path, default=ROOT / "data/prepared/private")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.result_dir, args.private_dir), allow_nan=False))
