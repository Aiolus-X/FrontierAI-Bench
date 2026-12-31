"""Local fixtures exercise the CPU pipeline. They are never accepted by score.py."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from evaluator.score import ROOT, COUNTS, pair_id, read_pairs, score, errors


def block(fp, i, matrix):
    fp.write(f"0 {i} 8\n")
    np.savetxt(fp, matrix, fmt="%.10f")


def fixture(root):
    rng = np.random.default_rng(3407)
    clouds = root / "data"
    clouds.mkdir()
    groups = {bench: [] for bench in COUNTS}
    scenes = []
    for bench in COUNTS:
        for scene, count in (("room", 1), ("office", 3)):
            scenes.append((bench, scene))
            folder = root / "benchmarks" / bench / scene
            folder.mkdir(parents=True)
            target = rng.normal(size=(180, 3))
            rng.shuffle(target)
            name = f"{bench}_{scene}"
            np.save(clouds / (name + "_0.npy"), target)
            with (folder / "gt.log").open("w") as log, (folder / "gt.info").open("w") as info:
                block(log, 1, np.eye(4))
                block(info, 1, np.eye(6))
                for idx in range(2, count + 2):
                    pose = np.eye(4)
                    pose[:3, :3] = Rotation.from_rotvec([0.02, -0.01, 0.03]).as_matrix()
                    pose[:3, 3] = rng.uniform(-0.7, 0.7, size=3)
                    source = (target - pose[:3, 3]) @ pose[:3, :3]
                    rng.shuffle(source)
                    filename = f"{name}_{idx}.npy"
                    np.save(clouds / filename, source)
                    block(log, idx, pose)
                    block(info, idx, np.eye(6))
                    groups[bench].append(dict(id=pair_id(bench, scene, 0, idx),
                                              target=name + "_0.npy", source=filename))
    (root / "pairs.json").write_text(json.dumps(groups))
    return read_pairs(root, scenes)


def main(root):
    pairs = fixture(root)
    assert len(pairs) == 8
    result = root / "result"
    subprocess.run([sys.executable, str(ROOT / "baseline" / "predict.py"), "--cpu-icp",
                    "--data-root", str(root), "--result-dir", str(result)], check=True)
    path = result / "registration.npz"
    with np.load(path, allow_pickle=False) as f:
        ids, poses = f["ids"], f["transforms"]
    clean = score(pairs, result)
    assert clean["score"] == clean["3DMatch_RR_pct"] == 100
    assert clean["3DLoMatch_RTE_m"] < 1e-5
    bad = poses.copy()
    bad[ids == "3DLoMatch/room/0/2", 0, 3] += 1.0
    np.savez(path, ids=ids[::-1], transforms=bad[::-1])
    assert score(pairs, result)["score"] == 50.0  # macro, not 3/4
    pose = np.eye(4)
    pose[0, 3] = 0.2
    assert not errors(np.eye(4), np.eye(6), pose)[0]
    pose[0, 3] = 0.19
    assert errors(np.eye(4), np.eye(6), pose)[0]
    pose[:3, :3] = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    assert not errors(np.eye(4), np.eye(6), pose)[0]

    def reject(names, matrices):
        np.savez(path, ids=names, transforms=matrices)
        try:
            score(pairs, result)
        except ValueError:
            return
        raise AssertionError("Malformed predictions were accepted")

    reject(ids[1:], poses[1:])
    reject(np.repeat(ids[:1], len(ids)), poses)
    reject(np.append(ids, "unexpected"), np.concatenate([poses, poses[:1]]))
    reject(ids, poses[:, :3])
    for row, col, value in ((0, 0, np.nan), (3, 0, 0.5), (1, 1, 2)):
        bad = poses.copy()
        bad[0, row, col] = value
        reject(ids, bad)
    reflected = poses.copy()
    reflected[0, :3, 0] *= -1
    reject(ids, reflected)
    print(json.dumps(dict(synthetic=True, model="trimmed ICP", rejected_invalid=8, **clean)))


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        main(Path(directory))
