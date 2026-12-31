"""Materialize the PU-Net development split and six blind test conditions."""
import argparse
import json
import secrets
import shutil
from pathlib import Path
import numpy as np
from io_utils import prepare, read_xyz, indexed, mesh_arrays


def build(out, root, seed, *, densities=(10000, 30000, 50000), counts=(40, 20, 4)):
    ntrain, ntest, holdout = counts
    train, test, private = root / "pointclouds/train", root / "pointclouds/test", out / "private"
    meshes = indexed(root / "meshes/test", ["*.off"], ntest)
    rng = np.random.default_rng(seed)
    source = {n: indexed(train / f"{n}_poisson", ["*.xyz"], ntrain) for n in densities}
    ids = sorted(source[densities[0]])
    if set(ids) & set(meshes) or any(sorted(src) != ids for src in source.values()):
        raise ValueError("Inconsistent PU-Net shape split")
    for n, paths in source.items():
        for name in ids:
            split = "val" if name in ids[-holdout:] else "train"
            target = out / "PUNet/pointclouds" / split / f"{n}_poisson"
            target.mkdir(exist_ok=True, parents=True)
            read_xyz(paths[name], n)
            shutil.copyfile(paths[name], target / paths[name].name)
    cases = {}
    slots = iter(rng.permutation(6 * ntest))
    for n in [densities[0], densities[-1]]:
        clean = indexed(test / f"{n}_poisson", ["*.xyz"], ntest)
        if clean.keys() != meshes.keys():
            raise ValueError("Unpaired test cloud or mesh")
        for k, name in enumerate(sorted(clean)):
            points = read_xyz(clean[name], n)
            vertices, faces = mesh_arrays(meshes[name])
            center = (points.min(0) + points.max(0)) / 2
            radius = np.linalg.norm(points - center, axis=1).max()
            if radius <= 0:
                raise ValueError(name)
            gt = (points - center) / radius
            np.savez(private / f"{k}_{n}.npz", gt=gt, v=(vertices - center) / radius, f=faces)
            for level in (10, 20, 25):
                ident = f"{next(slots):04d}"
                x = gt + rng.normal(0.0, level / 1000, gt.shape)
                np.savetxt(out / "inputs" / f"{ident}.xyz", x, fmt="%.10f")
                cases[ident] = [k, n, level]
    (private / "cases.json").write_text(json.dumps(cases, sort_keys=True))
    (private / "shapes.json").write_text(json.dumps(sorted(meshes)))
    (private / "seed.txt").write_text(str(seed) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="Directory PUNet containing pointclouds/ and meshes/")
    parser.add_argument("--out", default=Path(__file__).parent / "prepared", type=Path)
    parser.add_argument("--seed-file", type=Path, help="Replay a protected seed from a previous build")
    args = parser.parse_args()
    seed = int(args.seed_file.read_text()) if args.seed_file else secrets.randbits(128)
    prepare(args.out, build, args.raw, seed)
