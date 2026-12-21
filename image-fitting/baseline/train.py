"""Fit a fresh coordinate network to each image in a split on one GPU."""

import argparse
import json
import multiprocessing
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from metrics import psnr_db
from model import build_model
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from natural16 import BUDGET, ROOT, coordinates, image_ids, read_image


def fit(image_id, args, destination):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    seed = args.seed + int(image_id)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    pixels = read_image(args.data_dir, image_id).cuda().view(-1, 3)
    grid = coordinates(512, 512, pixels.device)
    model = build_model(args.method).cuda()
    stored_scalars = sum(p.numel() for p in model.parameters()) + sum(
        b.numel() for b in model.buffers()
    )
    if stored_scalars > BUDGET["max_parameters_per_image"]:
        raise ValueError(f"Model budget exceeded: {stored_scalars} scalars")
    # SIREN and FINER fit centered RGB; their exported decoders map back to [0, 1] units.
    initial_lr, loss_scale = (1e-3, 1.0) if args.method == "pe" else (5e-4, 4.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr, fused=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        mse = F.mse_loss(model(grid), pixels)
        optimizer.zero_grad(set_to_none=True)
        (loss_scale * mse).backward()
        optimizer.param_groups[0]["lr"] = initial_lr * 0.1 ** ((step - 1) / args.steps)
        optimizer.step()
        if step == 1 or step % 1000 == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        "image": image_id,
                        "step": step,
                        "train_psnr_db": psnr_db(mse.item()),
                    }
                ),
                flush=True,
            )
    torch.cuda.synchronize()
    metadata = {
        "method": args.method,
        "image_id": image_id,
        "steps": args.steps,
        "seed": seed,
        "gpu_model": torch.cuda.get_device_name(0),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "fit_seconds": time.perf_counter() - start,
    }
    decoder = torch.jit.script(model.eval().cpu())
    with tempfile.NamedTemporaryFile(dir=destination, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.jit.save(
            decoder, str(temporary), _extra_files={"fit.json": json.dumps(metadata)}
        )
        temporary.replace(destination / f"{image_id}.pt")
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("finer", "siren", "pe"), default="finer")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--steps", type=int, default=BUDGET["training_steps_per_image"])
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Concurrent independent fits on the selected GPU.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/natural")
    parser.add_argument("--result-dir", type=Path, help="Output root for this method.")
    args = parser.parse_args()
    if not 1 <= args.steps <= BUDGET["training_steps_per_image"]:
        parser.error("Use 1–10000 steps per image.")
    if args.split == "test" and args.steps != BUDGET["training_steps_per_image"]:
        parser.error("Test runs require 10000 steps per image.")
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU.")
    result_dir = args.result_dir
    if result_dir is None:
        result_dir = ROOT / "result"
        if args.method != "finer":
            result_dir = result_dir / "runs" / args.method
    destination = result_dir / args.split
    destination.mkdir(parents=True, exist_ok=True)
    ids = image_ids(args.split)
    if not 1 <= args.jobs <= len(ids):
        parser.error(f"--jobs must be between 1 and {len(ids)} for this split.")
    if any((destination / f"{i}.pt").exists() for i in ids):
        parser.error(
            f"Select a fresh result directory; existing decoders in {destination}."
        )
    print(
        json.dumps(
            {
                "method": args.method,
                "gpu": torch.cuda.get_device_name(),
                "split": args.split,
                "images": ids,
            }
        ),
        flush=True,
    )
    start = time.perf_counter()
    if args.jobs == 1:
        for image_id in ids:
            fit(image_id, args, destination)
    else:
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            fits = [pool.submit(fit, image_id, args, destination) for image_id in ids]
            for future in fits:
                future.result()
    seconds = time.perf_counter() - start
    timing = {
        "jobs": args.jobs,
        "split_wall_seconds": seconds,
        "image_steps_per_second": len(ids) * args.steps / seconds,
    }
    (destination / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
