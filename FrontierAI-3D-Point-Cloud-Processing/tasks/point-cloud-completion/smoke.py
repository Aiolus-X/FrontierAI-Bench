"""Synthetic I/O and scoring tests. Does not install or run Hyper-PCN."""
import json
import tempfile
from pathlib import Path

import numpy as np

from baseline.infer import export, mirror
from data.pcn import N_IN, N_OUT, categories, load_points, sample
from data.prepare import stage
from evaluator.score import evaluate, metrics


def reject(call):
    try:
        call()
    except (OSError, ValueError):
        return
    raise AssertionError("invalid submission was accepted")


def test(tmp):
    ids = [("catA", "one"), ("catA", "two"), ("catB", "three")]
    raw, data, result = tmp / "raw", tmp / "data", tmp / "result"
    rng = np.random.default_rng(61)
    scans = {}
    for tax, mid in ids:
        cloud = rng.normal(0, 0.14, (2500, 3)).astype(np.float32)
        partial = cloud.copy()
        partial[:, 2] = abs(partial[:, 2])
        scans[raw / "test/partial" / tax / mid / "00.pcd"] = partial
        scans[raw / "test/complete" / tax / f"{mid}.pcd"] = rng.normal(
            0, 0.14, (N_OUT, 3)).astype(np.float32)
        assert np.array_equal(sample(partial, tax, mid), sample(partial, tax, mid))
    short = sample(cloud[:1100], "cat", "short")
    assert short.shape == (N_IN, 3) and not np.any(short[1100:])
    for phase in ("inputs", "targets"):
        stage(raw, data, ids, phase, read=scans.__getitem__)
    export(mirror, data / "inputs", result, ids)

    def score():
        return evaluate(result, data / "targets", ids)

    obtained = score()
    assert 0 < obtained["score"] and 0 <= obtained["f1_at_0.01"] <= 1
    assert obtained["objects"] == 3
    macro = sum(c["cd_l1_x1000"] for c in obtained["per_class"].values()) / 2
    np.testing.assert_allclose(obtained["score"], macro)
    # Exact distances at and below the strict F1 threshold.
    np.testing.assert_allclose(metrics([[0., 0, 0]], [[0.01, 0, 0]]), (10, 0))
    np.testing.assert_allclose(metrics([[0., 0, 0]], [[0.005, 0, 0]]), (5, 1))
    np.testing.assert_allclose(metrics([[0., 0, 0]], [[0., 0, 0], [0.02, 0, 0]]), (5, 2 / 3))
    for tax, mid in ids:
        rel = Path(tax) / f"{mid}.npy"
        pred = result / "predictions" / rel
        pred.write_bytes((data / "targets" / rel).read_bytes())
    perfect = score()
    assert perfect["score"] == 0 and perfect["f1_at_0.01"] == 1
    extra = pred.with_name("unexpected.npy")
    extra.touch()
    reject(score)
    extra.unlink()
    pred.unlink()
    reject(score)
    pred.symlink_to(data / "targets" / rel)
    reject(score)
    pred.unlink()
    for bad in (np.zeros((N_OUT - 1, 3), np.float32), np.zeros((N_OUT, 3), np.float64),
                np.full((N_OUT, 3), np.nan, np.float32), np.full((N_OUT, 3), np.inf, np.float32)):
        np.save(pred, bad)
        reject(score)
    pred.write_bytes((data / "targets" / rel).read_bytes() + b"x")
    reject(lambda: load_points(pred, N_OUT))
    fake = tmp / "PCN.json"
    fake.write_text("[]")
    reject(lambda: categories(fake))
    print(json.dumps({"test": "synthetic-mirror", **obtained}, allow_nan=False))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pcn-test-") as root:
        test(Path(root))
