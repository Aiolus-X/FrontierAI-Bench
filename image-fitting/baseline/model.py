"""FINER coordinate network. Inputs are (row, column) in [-1, 1]."""

import math

import torch
from torch import nn


class FinerLayer(nn.Module):
    def __init__(self, inputs, width, first=False):
        super().__init__()
        self.affine = nn.Linear(inputs, width)
        bound = 1 / inputs if first else math.sqrt(6 / inputs) / 30
        nn.init.uniform_(self.affine.weight, -bound, bound)

    def forward(self, coordinates):
        value = self.affine(coordinates)
        phase = 30.0 * (1.0 + value.detach().abs()) * value
        return torch.sin(phase)


class ImageField(nn.Module):
    def __init__(self):
        super().__init__()
        width = 256
        self.layers = nn.Sequential(
            FinerLayer(2, width, first=True),
            *(FinerLayer(width, width) for _ in range(3)),
        )
        self.rgb = nn.Linear(width, 3)
        bound = math.sqrt(6 / width) / 30
        nn.init.uniform_(self.rgb.weight, -bound, bound)

    def forward(self, coordinates):
        return 0.5 * (self.rgb(self.layers(coordinates)) + 1.0)
