"""Sample-weighted top-1 validation accuracy."""

import time

import torch


@torch.inference_mode()
def accuracy(model, loader, device, deadline):
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total = 0
    for images, labels in loader:
        if time.monotonic() >= deadline:
            return None
        logits = model(images.to(device, non_blocking=True))
        correct += (logits.argmax(1) == labels.to(device, non_blocking=True)).sum()
        total += labels.numel()
    if not total:
        raise ValueError("Empty validation split")
    return correct.item() / total
