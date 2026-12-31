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
    a, b = nn_squared(pred, gt), nn_squared(gt, pred)
    # PDANS reduces both directional maxima together with mean(), not max().
    cd = (a.mean() + b.mean()) / 2
    hd = (a.max() + b.max()) / 2
    p2f = np.sqrt(surface(pred, v, f)).mean()
    return np.array([cd, hd, p2f]) * 1e3


def evaluate(result, private, *, ntest=127, count=8192):
    names = json.loads((private / "shapes.json").read_text())
    if len(names) != ntest or len(set(names)) != ntest:
        raise ValueError("Wrong PU1K test manifest")
    ids = [f"{i:04d}" for i in range(ntest)]
    validate_files(result, ids)
    rows = []
    for ident in ids:
        pred = xyz(result / f"{ident}.xyz", count)
        with np.load(private / f"{ident}.npz", allow_pickle=False) as ref:
            if ref["gt"].shape != (count, 3):
                raise ValueError("Invalid ground truth")
            rows.append(metrics(pred, **ref))
    cd, hd, p2f = np.mean(rows, axis=0)
    return {"score": cd, "CD": cd, "HD": hd, "P2F": p2f, "count": len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--private-dir", type=Path, default=ROOT / "data/prepared/private")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.result_dir, args.private_dir), allow_nan=False))
