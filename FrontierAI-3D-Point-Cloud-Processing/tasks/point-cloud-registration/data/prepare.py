"""Build training, clean-validation and label-free test inputs for R²."""
import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluator.score import DATA, MANIFEST, check_metadata, official_pairs, pair_id

REVISION = "e7a135af4c318ff3b8d7f6c963df094d7e4ea540"
URL = f"https://codeload.github.com/qinzheng93/GeoTransformer/tar.gz/{REVISION}"


def fetch_metadata(output):
    if output.exists():
        check_metadata(output, include_pickle=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp) / "source.tar.gz"
        subprocess.run(["curl", "-fSL", "--retry", "3", URL, "-o", str(archive)], check=True)
        dest = Path(tmp) / "metadata"
        prefix = f"GeoTransformer-{REVISION}/data/3DMatch/metadata/"
        with tarfile.open(archive) as src:
            for member in src:
                if not member.name.startswith(prefix) or not member.isfile():
                    continue
                name = member.name[len(prefix):]
                if name in MANIFEST:
                    path = dest / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with src.extractfile(member) as stream:
                        path.write_bytes(stream.read())
        check_metadata(dest, include_pickle=True)
        dest.rename(output)


def unordered(row):
    return tuple(sorted((row["pcd0"], row["pcd1"])))


def build_splits(metadata):
    check_metadata(metadata, include_pickle=True)
    counts = {"train": 20642, "val": 1331, "3DMatch": 1623, "3DLoMatch": 1781}
    raw = {}
    for name, size in counts.items():
        with (metadata / (name + ".pkl")).open("rb") as fp:
            raw[name] = pickle.load(fp)
        if len(raw[name]) != size or len({unordered(r) for r in raw[name]}) != size:
            raise ValueError(f"Wrong or duplicated split: {name}")
    train_keys = {unordered(r) for r in raw["train"]}
    clean_val = [r for r in raw["val"] if unordered(r) not in train_keys]
    if len(clean_val) != 1256:
        raise ValueError("Unexpected training/validation overlap")
    dev_keys = train_keys | {unordered(r) for r in clean_val}
    expected = official_pairs(metadata)
    test = {}
    for name in ("3DMatch", "3DLoMatch"):
        test[name] = []
        for r in raw[name]:
            if unordered(r) in dev_keys:
                raise ValueError("Test pair occurs in training or validation")
            k = pair_id(name, r["scene_name"], r["frag_id0"], r["frag_id1"])
            if k in expected:
                test[name].append({"id": k, "source": r["pcd1"], "target": r["pcd0"]})
    keys = [row["id"] for group in test.values() for row in group]
    if len(keys) != len(expected) or set(keys) != set(expected):
        raise ValueError("Test manifests disagree with official gt.log")
    return {"train": raw["train"], "val": clean_val}, test


def link_inputs(clouds, root, dev, test):
    paths = {row[k] for group in dev.values() for row in group for k in ("pcd0", "pcd1")}
    paths.update(row[k] for group in test.values() for row in group for k in ("source", "target"))
    for rel in sorted(paths):
        path = clouds / rel
        if not path.is_file() and not (path.parent / "fragments" / path.name).is_file():
            raise FileNotFoundError(f"Missing PARE-Net fragment: {path}")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        link = root / name
        src = (clouds / name).resolve(strict=True)
        if link.exists() or link.is_symlink():
            if link.resolve() != src:
                raise ValueError(f"{link} already points to a different dataset")
        else:
            link.symlink_to(src, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DATA)
    parser.add_argument("--fetch", action="store_true", help="Fetch pinned metadata if absent")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "r2")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clouds", type=Path, help="Extracted PARE-Net folder containing train/ and test/")
    mode.add_argument("--lists-only", action="store_true", help="Only build and audit the manifests")
    args = parser.parse_args()
    if args.fetch:
        fetch_metadata(args.metadata)
    if (args.output / "metadata").resolve() == args.metadata.resolve():
        raise ValueError("Keep original and cleaned metadata in separate directories")
    dev, test = build_splits(args.metadata)
    if args.clouds is not None:
        link_inputs(args.clouds, args.output / "data", dev, test)
    dst = args.output / "metadata"
    dst.mkdir(parents=True, exist_ok=True)
    for name, rows in dev.items():
        with (dst / (name + ".pkl")).open("wb") as fp:
            pickle.dump(rows, fp, protocol=4)
    (args.output / "pairs.json").write_text(json.dumps(test, indent=2) + "\n")
    print(json.dumps({name: len(rows) for name, rows in {**dev, **test}.items()}))


if __name__ == "__main__":
    main()
