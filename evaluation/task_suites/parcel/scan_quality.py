"""Detect flat renderer clear colours on residential scans with grey tile and white walls."""

import numpy as np


def flat_background_fraction(rgb):
    # A missing scan produces a single neutral background (228 here, 162 on
    # other renderer profiles). Count the densest five-bin neutral band.
    x = rgb.astype(np.int16)
    neutral = (abs(x[..., 0] - x[..., 1]) < 4) & (abs(x[..., 1] - x[..., 2]) < 4)
    histogram = np.bincount(x[..., 0][neutral], minlength=256)
    bands = np.convolve(histogram, np.ones(5, dtype=int), mode='same')
    return float(bands[120:241].max() / neutral.size)
