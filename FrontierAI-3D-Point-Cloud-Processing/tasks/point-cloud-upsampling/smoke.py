"""End-to-end test using temporary, synthetic raw data. Not a benchmark run."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "data"), str(ROOT / "evaluator")]
from prepare import build
from io_utils import prepare
from score import evaluate
from geometry import surface


def check_distances():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2]])
    x = np.array([[.25, .25, 1.], [-2., -1., 0.], [1., 1., 0.]])
    a, b = surface(x, v, f, reverse=True)
    np.testing.assert_allclose(a, [1, 5, 0.5])
    np.testing.assert_allclose(b, [0.5])
    np.testing.assert_allclose(surface(x[:1], v, f, min_area=1), [1.0625])


def check_rejections(score, result):
    p = result / "0000.xyz"
    original = p.read_bytes()
    n = len(original.splitlines())
    p.unlink()
    def reject():
        try:
            score()
        except ValueError:
            return
        raise AssertionError("Invalid submission was accepted")
    reject()
    for bad in (b"nan 0 1\n" * n, b"0 0 0\n" * (n - 1), b"0 1 2 3\n" * n):
        p.write_bytes(bad)
        reject()
    p.write_bytes(original)
    (result / "bogus.xyz").touch()
    reject()


def test(tmp):
    check_distances()
    raw, out, result = tmp / "raw", tmp / "prepared", tmp / "result"
    rng = np.random.default_rng(42)
    mesh = trimesh.creation.icosphere(subdivisions=1)
    def sample(n):
        tri = mesh.triangles[rng.integers(len(mesh.faces), size=n)]
        return (tri * rng.dirichlet(np.ones(3), n)[:, :, None]).sum(1)
    import h5py
    from prepare import TRAIN
    (raw / "train").mkdir(parents=True)
    with h5py.File(raw / "train" / TRAIN, "w") as h5:
        for size in [256, 1024]:
            h5[f"poisson_{size}"] = np.stack([sample(size), sample(size)])
    source = raw / "test/input_64"
    (source / "input_64").mkdir(parents=True)
    (source / "gt_256").mkdir()
    for name in ["a", "b"]:
        np.savetxt(source / f"input_64/{name}.xyz", sample(64))
        np.savetxt(source / f"gt_256/{name}.xyz", sample(256))
        mesh.export(source / f"{name}.off")
    prepare(out, lambda p: build(p, raw, source, ntrain=2, ntest=2, n=64))
    def score():
        return evaluate(result, out / "private", ntest=2, count=256)
    subprocess.run([sys.executable, "baseline/cpu.py", "--input-dir", str(out / "inputs"),
                    "--result-dir", str(result)], check=True)
    measured = score()
    assert measured["score"] > 0
    check_rejections(score, result)
    print(json.dumps({"synthetic_smoke_only": True, "metrics": measured}, allow_nan=False))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
