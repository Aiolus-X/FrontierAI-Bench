"""Training diagnostics in RGB units."""

import math


def psnr_db(rgb_mse):
    return -10 * math.log10(max(rgb_mse, 1e-12))
