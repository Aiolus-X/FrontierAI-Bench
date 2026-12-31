"""Independent evaluator. No imports from agent code and no pickle inputs."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from metric import evaluate


def load_prediction(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("unexpected prediction file: " + path.name)
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(a, np.ndarray) or a.dtype.kind not in "iuf":
        raise ValueError("numeric NPY expected")
    return a


def score(private, result, fixture=False):
    meta = json.loads((private / "manifest.json").read_text())
    if meta["fixture"] != fixture or meta["task"] != "segmentation":
        raise ValueError("unexpected task or evaluation mode")
    keys = meta["test"]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("invalid reference list")
    pred = result / "predictions"
    if pred.is_symlink() or {p.name for p in pred.iterdir()} != {k+".npy" for k in keys}:
        raise ValueError("missing or unexpected predictions")

    def pairs():
        for k in keys:
            label = np.load(private / (k + ".npy"), allow_pickle=False)
            yield label, load_prediction(pred / (k + ".npy"), 8192 + 8*len(label))

    return dict(evaluate(pairs()), samples=len(keys), fixture=fixture)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--result-dir", type=Path, default=os.getenv("PC_RESULT", "result"))
    cli.add_argument("--private-dir", type=Path,
                     default=Path(os.getenv("PC_DATA", "data/prepared")) / "private")
    cli.add_argument("--fixture", action="store_true")
    opt = cli.parse_args()
    print(json.dumps(score(opt.private_dir, opt.result_dir, opt.fixture), allow_nan=False))
