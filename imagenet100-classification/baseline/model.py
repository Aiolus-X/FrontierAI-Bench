"""ResNet-18 architecture and single-image inference for the result bundle."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.models import resnet18

CROP = 96


def build_model():
    return resnet18(weights=None, num_classes=100)


def eval_transform():
    return T.Compose(
        [
            T.Resize(112),
            T.CenterCrop(CROP),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )


@torch.inference_mode()
def predict(checkpoint, image):
    if not torch.cuda.is_available():
        raise RuntimeError("Inference requires an NVIDIA GPU with CUDA support.")
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(bundle["state_dict"], strict=True)
    model = model.cuda().eval()
    with Image.open(image) as source:
        sample = eval_transform()(source.convert("RGB")).unsqueeze(0)
    index = model(sample.cuda()).argmax(1).item()
    return {"class_index": index, "wnid": bundle["classes"][index]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(__file__).with_name("model.pt")
    )
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image)))
