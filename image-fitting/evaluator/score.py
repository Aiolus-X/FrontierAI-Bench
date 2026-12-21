"""Render submitted coordinate networks and score their full-resolution RGB reconstructions."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from natural16 import BUDGET, ROOT, coordinates, image_ids, read_image


def ssim(prediction, target):
    """Mean RGB SSIM with an 11x11 Gaussian window and valid borders."""
    x = prediction.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    axis = torch.arange(-5, 6, dtype=x.dtype, device=x.device)
    weights = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0)
    window = torch.outer(weights, weights).expand(3, 1, 11, 11).contiguous()

    def average(image):
        return F.conv2d(image, window, groups=3)

    mx, my = average(x), average(y)
    variance_x = average(x.square()) - mx.square()
    variance_y = average(y.square()) - my.square()
    covariance = average(x * y) - mx * my
    luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
    contrast = (2 * covariance + 0.03**2) / (variance_x + variance_y + 0.03**2)
    return (luminance * contrast).mean().item()


@torch.inference_mode()
def score_image(path, image_id, data_dir, split):
    extra = {"fit.json": ""}
    decoder = torch.jit.load(str(path), map_location="cuda", _extra_files=extra).eval()
    metadata = json.loads(extra["fit.json"])
    if metadata["image_id"] != image_id or type(metadata["steps"]) is not int:
        raise ValueError(f"Invalid fitting record for {image_id}")
    if not 1 <= metadata["steps"] <= BUDGET["training_steps_per_image"]:
        raise ValueError(f"Step budget exceeded for {image_id}")
    if split == "test" and metadata["steps"] != BUDGET["training_steps_per_image"]:
        raise ValueError(f"Incomplete test fit for {image_id}")
    peak_bytes = metadata["peak_memory_bytes"]
    if type(peak_bytes) is not int or peak_bytes <= 0:
        raise ValueError(f"Invalid peak memory for {image_id}")
    fit_seconds = float(metadata["fit_seconds"])
    if not math.isfinite(fit_seconds) or fit_seconds <= 0:
        raise ValueError(f"Invalid fitting time for {image_id}")
    parameters = sum(p.numel() for p in decoder.parameters())
    count = parameters + sum(b.numel() for b in decoder.buffers())
    if count > BUDGET["max_parameters_per_image"]:
        raise ValueError(f"{image_id} stores {count} scalars, above the model budget")
    target = read_image(data_dir, image_id).cuda()
    grid = coordinates(*target.shape[:2], target.device)
    output = torch.cat([decoder(batch) for batch in grid.split(16384)])
    if (
        output.shape != (len(grid), 3)
        or not output.is_floating_point()
        or not torch.isfinite(output).all()
    ):
        raise ValueError(
            f"Expected finite RGB predictions of shape [H*W, 3] for {image_id}"
        )
    prediction = output.reshape_as(target).float().clamp(0, 1)
    mse = (prediction.double() - target.double()).square().mean().item()
    return {
        "id": image_id,
        "psnr_db": -10 * math.log10(max(mse, 1e-12)),
        "ssim": ssim(prediction, target),
        "steps": metadata["steps"],
        "parameters": parameters,
        "gpu_model": metadata["gpu_model"],
        "fit_seconds": fit_seconds,
        "peak_memory_mib": peak_bytes / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/natural")
    args = parser.parse_args()
    ids = image_ids(args.split)
    directory = args.result_dir / args.split
    if {p.stem for p in directory.glob("*.pt")} != set(ids):
        parser.error(f"Expected exactly {len(ids)} decoders in {directory}.")
    if not torch.cuda.is_available():
        parser.error("Scoring requires a CUDA GPU.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    rows = [
        score_image(directory / f"{i}.pt", i, args.data_dir, args.split) for i in ids
    ]
    means = {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("psnr_db", "ssim", "fit_seconds", "parameters", "peak_memory_mib")
    }
    print(
        json.dumps(
            {
                "split": args.split,
                "num_images": len(rows),
                "mean": means,
                "total_fit_seconds": sum(row["fit_seconds"] for row in rows),
                "max_peak_memory_mib": max(row["peak_memory_mib"] for row in rows),
                "images": rows,
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
