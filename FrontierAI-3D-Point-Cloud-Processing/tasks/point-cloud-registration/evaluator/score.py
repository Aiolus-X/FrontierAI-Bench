"""Independent, scene-macro 3DLoMatch and 3DMatch evaluator. No network or torch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "private"
COUNTS = {"3DLoMatch": 1726, "3DMatch": 1279}
MANIFEST = json.loads((ROOT / "evaluator" / "metadata.json").read_text())


def check_metadata(root, include_pickle=False):
    """Check the pinned Git blobs before parsing any labels or unpickling splits."""
    for relative, expected in MANIFEST.items():
        if relative.endswith(".pkl") and not include_pickle:
            continue
        path = root / relative
        content = path.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
        if digest != expected:
            raise ValueError(f"GeoTransformer metadata mismatch: {path}")


def read_blocks(path, n):
    lines = path.read_text().splitlines()
    if not lines or len(lines) % (n + 1):
        raise ValueError(f"Truncated file: {path}")
    for i in range(0, len(lines), n + 1):
        a, b, _ = map(int, lines[i].split()[:3])
        rows = np.array([s.split() for s in lines[i + 1:i + n + 1]], dtype=np.float32)
        if rows.shape != (n, n) or not np.isfinite(rows).all():
            raise ValueError(f"Invalid matrix: {path}:{i + 2}")
        yield (a, b), rows


def pair_id(bench, scene, a, b):
    return f"{bench}/{scene}/{int(a)}/{int(b)}"


def read_pairs(root, scenes):
    pairs = {}
    for benchmark, scene in scenes:
        folder = root / "benchmarks" / benchmark / scene
        logs = read_blocks(folder / "gt.log", 4)
        infos = read_blocks(folder / "gt.info", 6)
        for (ids, pose), (other, info) in zip(logs, infos, strict=True):
            if ids != other or info[0, 0] <= 0:
                raise ValueError(f"Inconsistent gt.log/gt.info in {folder}: {ids}")
            a, b = ids
            if b <= a + 1:
                continue
            key = pair_id(benchmark, scene, a, b)
            if key in pairs:
                raise ValueError(f"Duplicate ground truth: {key}")
            pairs[key] = (pose, info)
    return pairs


def official_pairs(root):
    check_metadata(root)
    scenes = [tuple(k.split("/")[1:3]) for k in MANIFEST if k.endswith("/gt.log")]
    pairs = read_pairs(root, scenes)
    for bench, expected in COUNTS.items():
        subset = [x for x in pairs if x.startswith(bench + "/")]
        if len(subset) != expected or len({x.split("/")[1] for x in subset}) != 8:
            raise ValueError(f"Incorrect official pair count in {bench}")
    return pairs


def predictions(path, keys):
    n = len(keys)
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["ids", "transforms"]:
            raise ValueError("Expected only 'ids' and 'transforms'")
        ids, poses = data["ids"], data["transforms"]
    if ids.shape != (n,) or ids.dtype.kind != "U" or set(ids.tolist()) != set(keys):
        raise ValueError("Predictions must cover each expected pair exactly once")
    if poses.shape != (n, 4, 4) or poses.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Expected (N, 4, 4) float32/float64 transforms")
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("Non-finite or non-homogeneous transform")
    R = poses[:, :3, :3].astype(np.float64)
    if not np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-4, rtol=0) or not np.allclose(
        np.linalg.det(R), 1.0, atol=1e-4, rtol=0
    ):
        raise ValueError("Rotation matrices must belong to SO(3)")
    return dict(zip(ids, poses, strict=True))


def quaternion_vector(matrix):
    """Trace-based quaternion with the release's sign and float32 conventions.

    Official gt.log rotations have small rounding errors. Do not silently project
    them onto SO(3), which would change the information-weighted residual.
    """
    r = matrix.astype(np.float64)
    trace = np.trace(r)
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if trace > 0:
        q = np.r_[1 + trace, skew]
    else:
        # Use the largest diagonal axis to stay well-conditioned near 180 degrees.
        axis = 2 - np.argmax(np.diag(r)[::-1])
        q = np.r_[skew[axis], r[axis] + r[:, axis]]
        q[axis + 1] += 1 - trace
    q = (q / np.linalg.norm(q)).astype(np.float32)
    return -q[1:] if q[0] < 0 else q[1:]


def errors(truth, info, prediction):
    """R²/Redwood evaluates the translation and vector part of the relative quaternion."""
    relative = np.linalg.inv(truth) @ prediction
    diff = np.r_[relative[:3, 3], quaternion_vector(relative[:3, :3])]
    distance_sq = float(diff @ info @ diff / info[0, 0])
    if not np.isfinite(distance_sq):
        raise ValueError("Non-finite transformation error")
    angle_cos = (np.trace(prediction[:3, :3].T @ truth[:3, :3]) - 1.0) * 0.5
    return (distance_sq < 0.20**2,
            float(np.degrees(np.arccos(np.clip(angle_cos, -1.0, 1.0)))),
            float(np.linalg.norm(truth[:3, 3] - prediction[:3, 3])))


def score(pairs, result_dir):
    output = predictions(result_dir / "registration.npz", pairs)
    metrics = {}
    for bench in COUNTS:
        per_scene = {}
        for key, (pose, info) in pairs.items():
            name, scene, _, _ = key.split("/")
            if name == bench:
                per_scene.setdefault(scene, []).append(errors(pose, info, output[key]))
        rates, angles, distances = [], [], []
        for observations in per_scene.values():
            hits = [row for row in observations if row[0]]
            rates.append(len(hits) / len(observations))
            if hits:
                angles.append(np.mean([row[1] for row in hits]))
                distances.append(np.mean([row[2] for row in hits]))
        metrics[bench + "_RR_pct"] = 100.0 * float(np.mean(rates))
        metrics[bench + "_RRE_deg"] = float(np.mean(angles)) if angles else None
        metrics[bench + "_RTE_m"] = float(np.mean(distances)) if distances else None
        metrics[bench + "_pairs"] = sum(map(len, per_scene.values()))
    metrics["score"] = metrics["3DLoMatch_RR_pct"]
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--metadata", type=Path, default=DATA, help="Pinned GeoTransformer metadata directory")
    args = parser.parse_args()
    print(json.dumps(score(official_pairs(args.metadata), args.result_dir), allow_nan=False))
