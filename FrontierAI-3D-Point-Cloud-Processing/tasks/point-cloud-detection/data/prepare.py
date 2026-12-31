"""Prepare official ScanNet v2 arrays exported with V-DETR."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from urllib.request import urlopen
import numpy as np

IDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
SHA = {"train": "995d9cda4cb994ae2ff9897d75d1270ffdef03aac620b5b609f74a648f2680d6",
       "val": "c04425d97dcea788f68a05c87a38d91bec6f8b4f93220044fb7c80e426e63bd5"}
URL = ("https://raw.githubusercontent.com/ScanNet/ScanNet/"
       "3830fce7f8b2e48ef047ef7fd76ea5f62903f51c/Tasks/Benchmark/")


def get_names(folder, split, fixture):
    name = "scannetv2_" + split + ".txt"
    if folder is None:
        with urlopen(URL + name, timeout=45) as response:
            text = response.read().decode()
    else:
        text = (folder/name).read_text()
    keys = text.split()
    digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
    if not fixture and digest != SHA[split]:
        raise ValueError("unexpected ScanNet split " + name)
    if not all(re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", k) for k in keys):
        raise ValueError("invalid scan ID")
    return keys


def prepare(raw, lists, dest, fixture):
    names = {s: get_names(lists, s, fixture) for s in SHA}
    if set(names["train"]) & set(names["val"]):
        raise ValueError("split overlap")
    for d in ("train", "test", "private"):
        (dest/d).mkdir(parents=True, exist_ok=False)
    excluded = []
    for split, keys in names.items():
        kept = []
        for k in keys:
            boxes = np.load(raw/(k+"_bbox.npy"), allow_pickle=False)
            if boxes.ndim != 2 or boxes.shape[1] != 7 or not np.isfinite(boxes).all():
                raise ValueError("invalid boxes " + k)
            if not len(boxes):
                excluded.append(k)
                continue
            if not np.isin(boxes[:, 6], IDS).all() or np.any(boxes[:, 3:6] < 0):
                raise ValueError("bad NYU40 class or extent " + k)
            points = np.load(raw/(k+"_vert.npy"), mmap_mode="r")
            if (points.ndim != 2 or points.shape[1] != 6 or not len(points)
                    or not np.isfinite(points).all()):
                raise ValueError("aligned XYZRGB required " + k)
            if split == "train":
                for suffix in ("_ins_label.npy", "_sem_label.npy"):
                    if np.load(raw/(k+suffix), mmap_mode="r").shape != (len(points),):
                        raise ValueError("point label count " + k)
                for suffix in ("_vert.npy", "_bbox.npy", "_ins_label.npy", "_sem_label.npy"):
                    shutil.copyfile(raw/(k+suffix), dest/"train"/(k+suffix))
            else:
                np.save(dest/"test"/k, points)
                ref = boxes.astype(np.float64)
                ref[:, 6] = [IDS.index(v) for v in boxes[:, 6]]
                np.save(dest/"private"/k, ref)
            kept.append(k)
        if not kept:
            raise ValueError("empty split")
        (dest/("scannetv2_"+split+".txt")).write_text("\n".join(kept)+"\n")
        print(split, "kept", len(kept), "out of", len(keys))
    (dest/"private"/"manifest.json").write_text(json.dumps(dict(
        task="detection", fixture=fixture, test=kept, filtered_empty=excluded, class_ids=IDS)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--splits", type=Path)
    p.add_argument("--dest", type=Path, default=os.getenv("PC_DATA", "data/prepared"))
    p.add_argument("--fixture", action="store_true")
    a = p.parse_args()
    prepare(a.raw, a.raw if a.fixture else a.splits, a.dest, a.fixture)
