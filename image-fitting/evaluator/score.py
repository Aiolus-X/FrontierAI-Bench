"""Render submitted coordinate networks and score their full-resolution RGB reconstructions."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from natural16 import BUDGET, MANIFEST, ROOT, TASK, coordinates, image_ids, read_image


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
    if split != "dev" and metadata["steps"] != BUDGET["training_steps_per_image"]:
        raise ValueError(f"Expected 10000 steps for {image_id} in {split} evaluation")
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
        **({"method": metadata["method"]} if "method" in metadata else {}),
        "psnr_db": -10 * math.log10(max(mse, 1e-12)),
        "ssim": ssim(prediction, target),
        "steps": metadata["steps"],
        "parameters": parameters,
        "gpu_model": metadata["gpu_model"],
        "fit_seconds": fit_seconds,
        "peak_memory_mib": peak_bytes / 2**20,
    }


def decoder_paths(result_dir, split):
    paths = {}
    official = split == TASK["evaluation"]["official_split"]
    subsets = TASK["dataset"]["scoring"] if official else [split]
    for subset in subsets:
        directory = result_dir / subset
        ids = image_ids(subset)
        if {p.stem for p in directory.glob("*.pt")} != set(ids):
            raise ValueError(f"Expected exactly {len(ids)} decoders in {directory}.")
        if paths.keys() & set(ids):
            raise ValueError("Overlapping image IDs in the dataset manifest")
        paths.update((i, directory / f"{i}.pt") for i in ids)
    if official and (
        set(paths) != set(MANIFEST["sha256"])
        or len(paths) != TASK["evaluation"]["num_images"]
    ):
        raise ValueError(
            "Official split must cover every image in the pinned dataset exactly once."
        )
    return paths


def summarize(rows, split):
    if len({row["method"] for row in rows if "method" in row}) > 1:
        raise ValueError("The result directory contains more than one baseline method.")
    means = {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("psnr_db", "ssim", "fit_seconds", "parameters", "peak_memory_mib")
    }
    return {
        "task_id": TASK["id"],
        "protocol": TASK["protocol"],
        "split": split,
        "num_images": len(rows),
        "mean": means,
        "total_fit_seconds": sum(row["fit_seconds"] for row in rows),
        "max_peak_memory_mib": max(row["peak_memory_mib"] for row in rows),
        "images": rows,
    }


def compare_baselines(psnr_db):
    scores = {k: v for k, v in TASK["baselines"].items() if v["score"] is not None}
    if not scores:
        raise ValueError("No measured baselines in task.json")
    name = max(scores, key=lambda method: scores[method]["score"])
    reference = scores[name]["score"]
    return {
        "reference_method": name,
        "reference_psnr_db": reference,
        "delta_db": psnr_db - reference,
        "beats_reference": psnr_db > reference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("all", "dev", "test"),
        default=TASK["evaluation"]["official_split"],
        help="Official score on all 16 images, or a subset diagnostic.",
    )
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/natural")
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        help="Compare the official score to the best stored reference.",
    )
    args = parser.parse_args()
    if args.compare_baselines and args.split != "all":
        parser.error("Baseline comparisons require --split all.")
    try:
        paths = decoder_paths(args.result_dir, args.split)
    except ValueError as exc:
        parser.error(str(exc))
    if not torch.cuda.is_available():
        parser.error("Scoring requires a CUDA GPU.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    rows = [score_image(paths[i], i, args.data_dir, args.split) for i in sorted(paths)]
    report = summarize(rows, args.split)
    if args.compare_baselines:
        report["baseline_comparison"] = compare_baselines(report["mean"]["psnr_db"])
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
