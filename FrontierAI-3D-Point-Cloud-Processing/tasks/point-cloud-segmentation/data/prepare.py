"""Build a fixed room-wise split from S3DIS aligned annotations."""
import argparse
import io
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np

NAMES = "ceiling floor wall beam column window door chair table sofa bookcase board clutter".split()


def read_room(path):
    blocks = []
    for f in sorted(path.glob("*.txt")):
        name = f.stem.split("_")[0]
        label = NAMES.index(name) if name in NAMES else 12
        try:
            p = np.loadtxt(f, dtype=np.float32, ndmin=2)
        except ValueError:
            if f.as_posix().endswith("Area_5/hallway_6/Annotations/ceiling_1.txt"):
                # PointLiBR correction for a malformed character in the aligned release.
                t = f.read_text()
                p = np.loadtxt(io.StringIO(t[:5545347]+" "+t[5545348:]), dtype=np.float32, ndmin=2)
            else:
                raise
        if not len(p) or p.shape[1] != 6 or not np.isfinite(p).all():
            raise ValueError("bad annotation: " + str(f))
        blocks.append(np.column_stack((p, np.full(len(p), label, dtype=np.float32))))
    room = np.vstack(blocks)
    room[:, :3] -= room[:, :3].min(0)
    return room


def prepare(raw, dest, fixture):
    paths = sorted(raw.glob("Area_[1-6]/*/Annotations"))
    counts = Counter(p.parents[1].name for p in paths)
    expected = {"Area_"+str(i+1): n for i, n in enumerate([44, 40, 23, 49, 68, 48])}
    if not fixture and counts != expected:
        raise ValueError(f"Aligned S3DIS v1.2 expected {expected}, found {dict(counts)}")
    if not paths:
        raise ValueError("no rooms")
    for folder in ("train", "test", "private"):
        (dest/folder).mkdir(parents=True, exist_ok=False)
    test = []
    for path in paths:
        key = path.parents[1].name + "_" + path.parent.name
        data = read_room(path)
        if key.startswith("Area_5_"):
            test.append(key)
            np.save(dest/"private"/key, data[:, 6].astype(np.uint8))
            np.save(dest/"test"/key, data[:, :6].copy())
        else:
            np.save(dest/"train"/key, data)
    (dest/"private"/"manifest.json").write_text(json.dumps(dict(
        task="segmentation", fixture=fixture, test=test, classes=NAMES)))
    print("train/test rooms:", len(paths) - len(test), len(test))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--dest", type=Path, default=os.getenv("PC_DATA", "data/prepared"))
    p.add_argument("--fixture", action="store_true")
    a = p.parse_args()
    prepare(a.raw, a.dest, a.fixture)
