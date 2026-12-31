"""Common I/O for benchmark preparation, independent of model code."""
from pathlib import Path
import os
import tempfile
import numpy as np
import trimesh


def read_xyz(path, count):
    data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if data.shape != (count, 3) or not np.isfinite(data).all():
        raise ValueError(f"Invalid XYZ array {path}: {data.shape}, expected ({count}, 3)")
    return data


def mesh_arrays(path):
    mesh = trimesh.load_mesh(path, process=False)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if (not len(v) or not len(f) or not np.isfinite(v).all() or
            f.shape[1:] != (3,) or f.min() < 0 or f.max() >= len(v)):
        raise ValueError(f"Invalid triangle mesh: {path}")
    return v, f


def indexed(directory, patterns, expected):
    paths = {}
    for pattern in patterns:
        for p in sorted(directory.glob(pattern)):
            if p.stem in paths:
                raise ValueError(f"Duplicate shape ID: {p.stem}")
            paths[p.stem] = p
    if len(paths) != expected:
        raise ValueError(f"{directory}: expected {expected} shapes, got {len(paths)}")
    return paths


def prepare(out, builder, *args):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Choose a fresh destination: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "prepared"
        (staging / "inputs").mkdir(parents=True)
        (staging / "private").mkdir(mode=0o700)
        builder(staging, *args)
        os.rename(staging, out)
    print(out)
