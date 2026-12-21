"""Split-FINER coordinate network. Inputs are (row, column) in [-1, 1]."""

import math

import torch
from torch import nn


class SplitFinerLayer(nn.Module):
    def __init__(self, inputs, width, first=False):
        super().__init__()
        # The two affine branches share one matrix multiplication.
        self.affine = nn.Linear(inputs, 2 * width)
        bound = 1 / inputs if first else math.sqrt(6 / inputs) / 30
        nn.init.uniform_(self.affine.weight, -bound, bound)

    def forward(self, coordinates):
        value = self.affine(coordinates)
        phase = 30.0 * (1.0 + value.detach().abs()) * value
        left, right = torch.sin(phase).chunk(2, dim=-1)
        return left * right


class ImageField(nn.Module):
    def __init__(self):
        super().__init__()
        width = 256
        self.layers = nn.Sequential(
            SplitFinerLayer(2, width, first=True),
            *(SplitFinerLayer(width, width) for _ in range(3)),
        )
        self.rgb = nn.Linear(width, 3)
        bound = math.sqrt(6 / width) / 30
        nn.init.uniform_(self.rgb.weight, -bound, bound)

    def forward(self, coordinates):
        return 0.5 * (self.rgb(self.layers(coordinates)) + 1.0)
