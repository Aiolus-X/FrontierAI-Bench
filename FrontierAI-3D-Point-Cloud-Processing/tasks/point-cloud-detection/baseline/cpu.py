"""Voxel clustering with learned log-size prototypes, independent of V-DETR."""
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

IDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
DATA = Path(os.getenv("PC_DATA", "data/prepared"))
WORK = Path(os.getenv("PC_WORK", "run"))
PRED = Path(os.getenv("PC_RESULT", "result"))/"predictions"


def features(d):
    return np.log(np.maximum(np.c_[np.sort(d[:, :2], axis=1), d[:, 2]], 0.01))


def fit():
    b = np.vstack([np.load(p) for p in sorted((DATA/"train").glob("*_bbox.npy"))])
    y = np.unique(b[:, 6]).astype(int)
    mu = np.vstack([np.median(features(b[b[:, 6] == k, 3:6]), axis=0) for k in y])
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez(WORK/"model.npz", mu=mu, classes=np.array([IDS.index(k) for k in y]))


def proposals(x):
    z = x[:, 2]
    xyz = x[(z > np.percentile(z, 2)+0.06) & (z < np.percentile(z, 99.5)), :3]
    if not len(xyz):
        return
    voxel, inv = np.unique(np.floor(xyz/0.08).astype(int), axis=0, return_inverse=True)
    ij = cKDTree(voxel).query_pairs(1.75, output_type="ndarray")
    graph = coo_matrix((np.ones(len(ij)), ij.T), shape=(len(voxel), len(voxel)))
    _, labels = connected_components(graph, directed=False)
    point_labels = labels[inv]
    order = np.argsort(point_labels)
    for group in np.split(order, np.cumsum(np.bincount(point_labels))[:-1]):
        if len(group) < 20:
            continue
        lo, hi = xyz[group].min(0), xyz[group].max(0)
        if (hi - lo > 0.02).all() and (hi - lo < 5).all():
            yield np.r_[(lo+hi)/2, hi-lo]


def predict():
    with np.load(WORK/"model.npz") as m:
        mu, classes = m["mu"], m["classes"]
    PRED.mkdir(parents=True, exist_ok=False)
    for f in sorted((DATA/"test").glob("*.npy")):
        boxes = np.array(list(proposals(np.load(f)))).reshape(-1, 6)
        d = ((features(boxes[:, 3:])[:, None, :]-mu)**2).sum(2)
        out = np.c_[boxes, classes[d.argmin(1)], np.exp(-d.min(1))]
        np.save(PRED/f.name, out[np.argsort(-out[:, 7])[:20000]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "predict"])
    fit() if p.parse_args().step == "train" else predict()
