"""Prepare ImageFolder splits from the ten pinned ImageNet-100 CMC zip files."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"


def export_split(archives, stage, split, counts, validation_per_class):
    seen = set()
    for part in range(1, 6):
        path = archives / f"imagenet100_cmc_{split}_part{part:02}.zip"
        with ZipFile(path) as archive:
            groups = {}
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                member = PurePosixPath(entry.filename)
                if len(member.parts) != 3 or member.parts[0] != split:
                    raise ValueError(f"Unexpected archive entry: {entry.filename}")
                _, wnid, filename = member.parts
                if wnid not in counts or member.suffix.lower() not in {".jpg", ".jpeg"}:
                    raise ValueError(f"Unexpected image: {entry.filename}")
                group = groups.setdefault(wnid, {})
                if filename in group:
                    raise ValueError(f"Duplicate image: {entry.filename}")
                group[filename] = entry

            for wnid, entries in groups.items():
                expected = counts[wnid] if split == "train" else 50
                if wnid in seen or len(entries) != expected:
                    raise ValueError(
                        f"Wrong image count or repeated class: {split}/{wnid}"
                    )
                seen.add(wnid)
                # Independent of ZIP ordering and Python's random/hash seed.
                ranked = sorted(
                    entries,
                    key=lambda name: (hashlib.sha256(name.encode()).digest(), name),
                )
                held_out = (
                    set(ranked[:validation_per_class]) if split == "train" else set()
                )
                for filename, entry in entries.items():
                    target = (
                        "test"
                        if split == "val"
                        else ("val" if filename in held_out else "train")
                    )
                    directory = stage / target / wnid
                    directory.mkdir(parents=True, exist_ok=True)
                    with (
                        archive.open(entry) as src,
                        (directory / filename).open("xb") as dst,
                    ):
                        shutil.copyfileobj(src, dst)
    if seen != set(counts):
        raise ValueError(f"Missing {split} classes: {sorted(set(counts) - seen)}")


def prepare(archives, output, counts):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        for split in ("train", "val"):
            export_split(archives, stage, split, counts, validation_per_class=50)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA / "prepared")
    args = parser.parse_args()
    prepare(
        args.archives, args.output, json.loads((DATA / "train_counts.json").read_text())
    )
