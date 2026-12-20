"""Score one result bundle on the organizer's prepared ImageNet-100 test directory."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

TASK = Path(__file__).resolve().parents[1]


def test_images(test_dir, classes):
    transform = T.Compose(
        [
            T.Resize(112),
            T.CenterCrop(96),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    dataset = ImageFolder(test_dir, transform=transform)
    expected = [
        test_dir / wnid / f"{wnid}_{i:06}.jpg" for wnid in classes for i in range(50)
    ]
    actual = [Path(path) for path, _ in dataset.samples]
    if dataset.classes != classes or actual != expected:
        raise ValueError("Scoring requires the 50 images in each canonical test class")
    return dataset


def load_submission(path, classes):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("architecture") != "resnet18" or bundle.get("classes") != classes:
        raise ValueError("Expected ResNet-18 with the benchmark's ordered 100 WNIDs")
    model = resnet18(weights=None, num_classes=100)
    model.load_state_dict(bundle["state_dict"], strict=True)
    return model.eval()


@torch.inference_mode()
def evaluate(model, loader):
    model = model.cuda().eval()
    correct = torch.zeros((), dtype=torch.int64, device="cuda")
    total = 0
    for images, labels in loader:
        logits = model(images.cuda(non_blocking=True))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model output")
        correct += (logits.argmax(1) == labels.cuda(non_blocking=True)).sum()
        total += labels.numel()
    if not total:
        raise ValueError("Empty test set")
    hits = correct.item()
    return {"accuracy": hits / total, "correct": hits, "total": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=TASK / "data/prepared/test")
    parser.add_argument("--result-dir", type=Path, default=TASK / "result")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.workers < 8:
        parser.error("Use a positive batch size and 0–7 workers")
    if not torch.cuda.is_available():
        parser.error("Evaluation requires an NVIDIA GPU with CUDA support.")
    torch.set_num_threads(max(1, 8 - args.workers))
    classes = sorted(json.loads((TASK / "data/train_counts.json").read_text()))
    dataset = test_images(args.test_dir, classes)
    model = load_submission(args.result_dir / "model.pt", classes)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True
    )
    print(json.dumps(evaluate(model, loader)))


if __name__ == "__main__":
    main()
