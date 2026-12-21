"""Optimization diagnostics on a sampled pixel batch."""

import math


def batch_psnr(rgb_mse):
    return -10 * math.log10(max(rgb_mse, 1e-12))
