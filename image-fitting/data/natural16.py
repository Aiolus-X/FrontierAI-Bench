"""Image identities, RGB targets and the coordinate convention for Natural-Image-16."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "task.json").read_text())
MANIFEST = json.loads((ROOT / TASK["dataset"]["manifest"]).read_text())
BUDGET = TASK["resources"]


def image_ids(split):
    return TASK["dataset"]["splits"][split]["image_ids"]


def read_image(directory, image_id):
    path = directory / f"{image_id}.png"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST["sha256"][image_id]:
        raise ValueError(f"Image checksum mismatch: {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (512, 512):
            raise ValueError(f"Expected a 512 x 512 RGB image: {path}")
        return torch.from_numpy(np.array(image)).float().div_(255)


def coordinates(height, width, device):
    row = torch.linspace(-1, 1, height, device=device)
    col = torch.linspace(-1, 1, width, device=device)
    return torch.stack(torch.meshgrid(row, col, indexing="ij"), dim=-1).reshape(-1, 2)
