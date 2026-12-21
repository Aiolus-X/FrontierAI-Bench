"""Image-fitting baselines. Inputs are (row, column) in [-1, 1]."""

import math

import torch
from torch import nn


class SineLayer(nn.Module):
    def __init__(self, inputs, width, first=False):
        super().__init__()
        self.affine = nn.Linear(inputs, width)
        bound = 1 / inputs if first else math.sqrt(6 / inputs) / 30
        nn.init.uniform_(self.affine.weight, -bound, bound)

    def forward(self, coordinates):
        return torch.sin(30.0 * self.affine(coordinates))


class FinerLayer(SineLayer):
    def forward(self, coordinates):
        value = self.affine(coordinates)
        phase = 30.0 * (1.0 + value.detach().abs()) * value
        return torch.sin(phase)


class ImageField(nn.Module):
    def __init__(self, layer=FinerLayer):
        super().__init__()
        width = 256
        self.layers = nn.Sequential(
            layer(2, width, first=True),
            *(layer(width, width) for _ in range(3)),
        )
        self.rgb = nn.Linear(width, 3)
        bound = math.sqrt(6 / width) / 30
        nn.init.uniform_(self.rgb.weight, -bound, bound)

    def forward(self, coordinates):
        return 0.5 * (self.rgb(self.layers(coordinates)) + 1.0)


class PEField(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(10, dtype=torch.float32)
        )
        layers = []
        for inputs in (42, 256, 256, 256):
            layers.extend([nn.Linear(inputs, 256), nn.ReLU(inplace=True)])
        self.layers = nn.Sequential(*layers, nn.Linear(256, 3))

    def forward(self, coordinates):
        phase = coordinates.unsqueeze(1) * self.frequencies.view(1, -1, 1)
        features = torch.stack((phase.sin(), phase.cos()), dim=2).flatten(1)
        return self.layers(torch.cat((coordinates, features), dim=1))


def build_model(method):
    if method == "finer":
        return ImageField()
    if method == "siren":
        return ImageField(SineLayer)
    if method == "pe":
        return PEField()
    raise ValueError(f"Unknown image-fitting method: {method}")
