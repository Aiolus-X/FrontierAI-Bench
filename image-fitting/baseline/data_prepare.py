"""Fetch and verify the 16 original PNG files used in the benchmark."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"


def prepare(directory):
    root = DATA.parent
    task = json.loads((root / "task.json").read_text())
    manifest = json.loads((root / task["dataset"]["manifest"]).read_text())
    directory.mkdir(parents=True, exist_ok=True)
    for image_id, expected in manifest["sha256"].items():
        path = directory / f"{image_id}.png"
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(f"{manifest['base_url']}/{path.name}", timeout=60) as source:
            content = source.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Download failed checksum validation: {path.name}")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(content)
        Path(f.name).replace(path)
    print(f"Verified {len(manifest['sha256'])} images in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA / "natural")
    prepare(parser.parse_args().data_dir)
