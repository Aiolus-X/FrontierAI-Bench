"""Validate the released PU1K HDF5, pair XYZs and retain test meshes separately."""
import argparse
import json
import shutil
import sys
from pathlib import Path
import h5py
import numpy as np
from io_utils import prepare, read_xyz, indexed, mesh_arrays

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluator"))
from geometry import surface

TRAIN = "pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5"


def build(out, root, meshes, *, ntrain=69000, ntest=127, n=2048):
    h5 = root / "train" / TRAIN
    with h5py.File(h5, "r") as dataset:
        for count in (256, 1024):
            array = dataset[f"poisson_{count}"]
            if array.shape != (ntrain, count, 3):
                raise ValueError(f"Bad shape for {array.name}: {array.shape}")
            for begin in range(0, ntrain, 512):
                if not np.isfinite(array[begin:begin+512]).all():
                    raise ValueError(f"Nonfinite values in {array.name}")
    (out / "train").mkdir()
    shutil.copyfile(h5, out / "train" / TRAIN)
    source = root / f"test/input_{n}"
    inputs = indexed(source / f"input_{n}", ["*.xyz"], ntest)
    gt = indexed(source / f"gt_{4*n}", ["*.xyz"], ntest)
    if gt.keys() != inputs.keys():
        raise ValueError("Mismatched input and reference shape IDs")
    by_name = {}
    for path in meshes.rglob("*"):
        if path.suffix.lower() in (".off", ".obj", ".ply") and path.stem in gt:
            if path.stem in by_name:
                raise ValueError(f"Ambiguous mesh: {path.stem}")
            by_name[path.stem] = path
    if by_name.keys() != gt.keys():
        raise ValueError(f"Missing meshes: {sorted(gt.keys() - by_name.keys())[:5]}")
    for i, name in enumerate(sorted(inputs)):
        x, y = read_xyz(inputs[name], n), read_xyz(gt[name], n*4)
        vertices, faces = mesh_arrays(by_name[name])
        # Reject mismatched frames; never optimize an alignment against a prediction.
        sample = np.vstack((x[::max(1, n//64)], y[::max(1, n//16)]))
        size = np.linalg.norm(np.ptp(y, axis=0))
        if size <= 0 or np.sqrt(surface(sample, vertices, faces)).mean() > 0.01 * size:
            raise ValueError(f"Mesh, input and target must share the PU1K coordinate frame: {name}")
        np.savetxt(out / "inputs" / f"{i:04d}.xyz", x, fmt="%.10f")
        np.savez(out / "private" / f"{i:04d}.npz", gt=y, v=vertices, f=faces)
    (out / "private/shapes.json").write_text(json.dumps(sorted(gt)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="PU1K root containing train/ and test/")
    parser.add_argument("--mesh-root", required=True, type=Path, help="Tree of meshes keyed by XYZ stem")
    parser.add_argument("--out", default=Path(__file__).parent / "prepared", type=Path)
    args = parser.parse_args()
    prepare(args.out, build, args.raw, args.mesh_root)
