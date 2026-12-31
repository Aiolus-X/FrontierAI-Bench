"""Prepare train/val paths and separate blind PCN inputs from scoring targets."""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.pcn import N_OUT, PREPARED, RAW, REPO, categories, objects, sample, validate


def read_scan(path):
    import open3d as o3d

    if not path.is_file():
        raise FileNotFoundError(path)
    points = np.asarray(o3d.io.read_point_cloud(str(path)).points, dtype=np.float32)
    if not len(points):
        raise ValueError(f"{path}: empty scan")
    return validate(points, len(points), path)


def check_training(root, rows):
    for split in ("train", "val"):
        ids = objects(rows, split)
        for taxonomy, mid in ids:
            partial = root / split / "partial" / taxonomy / mid
            paths = [partial / f"{view:02d}.pcd" for view in range(8 if split == "train" else 1)]
            paths.append(root / split / "complete" / taxonomy / f"{mid}.pcd")
            for path in paths:
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
        print(f"{split}: {len(ids)} objects")


def stage(root, dest, ids, kind, read=read_scan):
    for taxonomy, mid in ids:
        if kind == "inputs":
            path = root / "test/partial" / taxonomy / mid / "00.pcd"
            points = sample(read(path), taxonomy, mid)
        elif kind == "targets":
            path = root / "test/complete" / taxonomy / f"{mid}.pcd"
            points = validate(read(path), N_OUT, path)
        else:
            raise ValueError(kind)
        out = dest / kind / taxonomy / f"{mid}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, points, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["train", "inputs", "targets", "all"], default="all")
    parser.add_argument("--root", type=Path, default=RAW)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--manifest", type=Path, default=REPO / "data/PCN/PCN.json")
    args = parser.parse_args()
    rows = categories(args.manifest)
    if args.phase in ("train", "all"):
        check_training(args.root, rows)
    ids = objects(rows)
    for kind in ("inputs", "targets"):
        if args.phase in (kind, "all"):
            stage(args.root, args.prepared, ids, kind)
            print(f"{kind}: {len(ids)} objects")
    args.prepared.mkdir(parents=True, exist_ok=True)
    target = args.prepared / "PCN.json"
    if target.resolve() != args.manifest.resolve():
        shutil.copyfile(args.manifest, target)


if __name__ == "__main__":
    main()
