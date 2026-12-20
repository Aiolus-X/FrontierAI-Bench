"""Train the benchmark ResNet-18 from random initialization."""

import time

START = time.monotonic()

import argparse
import json
import math
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from metrics import accuracy
from model import CROP, build_model, eval_transform
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

TASK = Path(__file__).resolve().parents[1]


def training_data(root, counts):
    augment = T.Compose(
        [
            T.RandomResizedCrop(CROP, scale=(0.35, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    train = ImageFolder(root / "train", transform=augment)
    val = ImageFolder(root / "val", transform=eval_transform())
    for dataset, expected in [
        (train, [counts[k] - 50 for k in sorted(counts)]),
        (val, [50] * len(counts)),
    ]:
        histogram = Counter(dataset.targets)
        if (
            dataset.classes != sorted(counts)
            or [histogram[i] for i in range(len(counts))] != expected
        ):
            raise ValueError(
                f"Class list or counts differ from the prepared split: {dataset.root}"
            )
    return train, val


def learning_rate(progress, peak):
    warmup = 0.05
    if progress < warmup:
        return peak * (0.1 + 0.9 * progress / warmup)
    return peak * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))) / 2


def fit(args, budget, train, val):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a local smoke test.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, budget["cpu"] - args.workers))
    options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": cuda,
    }
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    model = build_model().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4, nesterov=True
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    end = START + budget["timeout_seconds"] - 10  # leave time to sync and serialize
    planned_steps = len(train_loader) * args.epochs
    updates = 0
    best = None
    args.result_dir.mkdir(parents=True, exist_ok=True)
    target = args.result_dir / "model.pt"
    if target.exists():
        raise FileExistsError(
            f"Checkpoint exists. Select a fresh --result-dir: {target}"
        )
    shutil.copyfile(Path(__file__).with_name("model.py"), args.result_dir / "infer.py")

    def save(val_accuracy):
        temporary = target.with_suffix(".pt.tmp")
        torch.save(
            {
                "architecture": "resnet18",
                "classes": train.classes,
                "state_dict": model.state_dict(),
                "updates": updates,
                "val_accuracy": val_accuracy,
                "seed": args.seed,
            },
            temporary,
        )
        os.replace(temporary, target)

    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            if time.monotonic() >= end:
                break
            progress = updates / planned_steps
            optimizer.param_groups[0]["lr"] = learning_rate(
                progress, 0.1 * args.batch_size / 256
            )
            optimizer.zero_grad(set_to_none=True)
            images = images.to(
                device, memory_format=torch.channels_last, non_blocking=True
            )
            with torch.autocast(device_type=device.type, enabled=cuda):
                loss = criterion(model(images), labels.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            updates += 1
        if time.monotonic() >= end:
            break
        score = accuracy(model, val_loader, device, end)
        if score is None:
            break
        if best is None or score > best:
            best = score
            save(best)
        print(
            json.dumps({"epoch": epoch + 1, "updates": updates, "val_accuracy": score}),
            flush=True,
        )
    if not updates:
        raise RuntimeError("Time budget expired before the first optimizer step")
    if best is None:
        save(None)
    print(
        json.dumps(
            {
                "checkpoint": str(target),
                "total_updates": updates,
                "best_val_accuracy": best,
                "elapsed_seconds": round(time.monotonic() - START, 2),
            }
        ),
        flush=True,
    )


def main():
    budget = json.loads((TASK / "source.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=TASK / "data/prepared")
    parser.add_argument("--result-dir", type=Path, default=TASK / "result")
    parser.add_argument("--epochs", type=int, default=budget["training_epochs"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.epochs <= budget["training_epochs"]:
        parser.error(f"--epochs must be in [1, {budget['training_epochs']}]")
    if not 0 <= args.workers < budget["cpu"] or args.batch_size < 1:
        parser.error("Worker count exceeds CPU budget or batch size is invalid")
    counts = json.loads((TASK / "data/train_counts.json").read_text())
    train, val = training_data(args.data_dir, counts)
    fit(args, budget, train, val)


if __name__ == "__main__":
    main()
