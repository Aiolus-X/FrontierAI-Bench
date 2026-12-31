"""PCN official split, deterministic partial scans and numeric point-cloud files."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
RAW = Path(os.getenv("PCN_ROOT", TASK / "data/PCN")).expanduser().resolve()
PREPARED = Path(os.getenv("PCN_PREPARED", TASK / "data/prepared")).expanduser().resolve()
REPO = TASK / "env/Hyper-PCN"
MANIFEST_SHA256 = "ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2"
N_IN, N_OUT = 2048, 16384


def categories(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"{path}: use the pinned Hyper-PCN data/PCN/PCN.json")
    return json.loads(raw)


def objects(rows, split="test"):
    return [(row["taxonomy_id"], mid) for row in rows for mid in row[split]]


def sample(scan, taxonomy, mid):
    """Freeze test view 00 and shuffle by object, independent of file iteration order."""
    seed = int.from_bytes(hashlib.sha256(f"{taxonomy}/{mid}/00".encode()).digest()[:8], "big")
    idx = np.random.Generator(np.random.PCG64(seed)).permutation(len(scan))[:N_IN]
    points = np.zeros((N_IN, 3), dtype=np.float32)
    points[:len(idx)] = scan[idx]
    return points


def validate(points, count, path):
    if not isinstance(points, np.ndarray) or points.dtype != np.dtype("<f4"):
        raise ValueError(f"{path}: expected float32 XYZ")
    if points.shape != (count, 3) or not np.isfinite(points).all():
        raise ValueError(f"{path}: expected {count} finite XYZ vectors")
    return points


def load_points(path, count):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: expected a regular .npy file")
    # Inspect the header before allocating arrays. No pickle or trailing payload.
    with path.open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f"{path}: expected .npy v1 or v2")
        shape, fortran, dtype = readers[version](handle)
        if shape != (count, 3) or dtype != np.dtype("<f4"):
            raise ValueError(f"{path}: expected [{count}, 3] float32")
        raw = handle.read(count * 12 + 1)
        if len(raw) != count * 12:
            raise ValueError(f"{path}: unexpected file length")
    points = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran else "C")
    return validate(points, count, path)
