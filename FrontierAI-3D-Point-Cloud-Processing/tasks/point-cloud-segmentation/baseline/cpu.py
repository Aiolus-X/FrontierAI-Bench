"""A trainable Gaussian classifier using color, height and local geometry."""
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

DATA = Path(os.getenv("PC_DATA", "data/prepared"))
WORK = Path(os.getenv("PC_WORK", "run"))
PRED = Path(os.getenv("PC_RESULT", "result"))/"predictions"


def features(room, ids):
    xyz = room[:, :3]
    refs = xyz[::max(1, len(xyz)//80000)]
    tree = cKDTree(refs)
    span = np.maximum(xyz.max(0) - xyz.min(0), 0.01)
    for start in range(0, len(ids), 32768):
        idx = ids[start:start+32768]
        p = xyz[idx]
        _, nn = tree.query(p, k=list(range(1, min(12, len(refs))+1)))
        local = refs[nn].std(axis=1)
        yield idx, np.c_[p/span, room[idx, 3:6]/255, p[:, 2], local].astype(float)


def fit():
    rng = np.random.default_rng(42)
    count = np.zeros(13)
    moment = np.zeros((13, 10))
    square = np.zeros_like(moment)
    for f in sorted((DATA/"train").glob("*.npy")):
        a = np.load(f, mmap_mode="r")
        ids = rng.choice(len(a), min(len(a), 12000), replace=False)
        for idx, x in features(a, ids):
            label = a[idx, 6].astype(int)
            np.add.at(count, label, 1)
            np.add.at(moment, label, x)
            np.add.at(square, label, x*x)
    if not count.sum():
        raise ValueError("empty training set")
    total = np.maximum(1, count[:, None])
    mean = moment/total
    var = np.maximum(square/total-mean**2, 1e-4)
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez(WORK/"model.npz", mean=mean, var=var, count=count)


def predict():
    with np.load(WORK/"model.npz", allow_pickle=False) as model:
        mu, var, count = [model[x] for x in ("mean", "var", "count")]
    PRED.mkdir(parents=True, exist_ok=False)
    for f in sorted((DATA/"test").glob("*.npy")):
        a = np.load(f, mmap_mode="r")
        y = np.empty(len(a), dtype=np.uint8)
        for idx, x in features(a, np.arange(len(a))):
            nll = (((x[:, None, :] - mu)**2 / var) + np.log(var)).sum(2)
            nll[:, count == 0] = np.inf
            y[idx] = nll.argmin(axis=1)
        np.save(PRED/f.name, y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "predict"])
    fit() if p.parse_args().step == "train" else predict()
