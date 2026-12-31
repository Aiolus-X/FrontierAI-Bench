"""Independent PCN evaluator. Never imports or executes submission code."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.pcn import N_OUT, PREPARED, TASK, categories, load_points, objects


def metrics(pred, truth):
    forward = cKDTree(truth).query(pred)[0]
    backward = cKDTree(pred).query(truth)[0]
    cd = 500.0 * (forward.mean() + backward.mean())
    p = np.mean(forward < 0.01)
    r = np.mean(backward < 0.01)
    return float(cd), float(2 * p * r / (p + r)) if p + r else 0.0


def check_coverage(folder, ids):
    expected = defaultdict(set)
    for taxonomy, mid in ids:
        expected[taxonomy].add(mid + ".npy")
    if not expected or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"{folder}: missing predictions directory")
    if set(expected) != {p.name for p in folder.iterdir()}:
        raise ValueError(f"{folder}: missing or unexpected category")
    for taxonomy, names in expected.items():
        directory = folder / taxonomy
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"{directory}: invalid category directory")
        actual = {p.name for p in directory.iterdir()}
        if actual != names:
            raise ValueError(f"{directory}: {len(names - actual)} missing, {len(actual - names)} extra")


def evaluate(result_dir, target_dir, ids):
    folder = result_dir / "predictions"
    check_coverage(folder, ids)
    values = defaultdict(list)
    for taxonomy, mid in ids:
        rel = Path(taxonomy) / (mid + ".npy")
        pred = load_points(folder / rel, N_OUT)
        truth = load_points(target_dir / rel, N_OUT)
        values[taxonomy].append(metrics(pred, truth))
    per_class = {key: np.mean(val, axis=0) for key, val in values.items()}
    cd, f1 = np.mean(list(per_class.values()), axis=0).tolist()
    return {"score": cd, "cd_l1_x1000": cd, "f1_at_0.01": f1, "objects": len(ids),
            "per_class": {k: {"cd_l1_x1000": float(x), "f1_at_0.01": float(y)}
                          for k, (x, y) in per_class.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=TASK / "result")
    parser.add_argument("--data-dir", type=Path, default=PREPARED)
    args = parser.parse_args()
    ids = objects(categories(args.data_dir / "PCN.json"))
    scores = evaluate(args.result_dir, args.data_dir / "targets", ids)
    print(json.dumps(scores, allow_nan=False))


if __name__ == "__main__":
    main()
