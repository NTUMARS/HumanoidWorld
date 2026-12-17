"""Training length and checkpoint steps.

Datasets differ a lot in episode length (about 210 to 2070 frames per episode), so the number of optimizer steps is
scaled with it: steps = base steps of the model x mean frames per episode / 544.33, rounded up to 1000. 544.33 is the
mean of the A20 basket-transfer data, for which the base steps were chosen.
"""
from __future__ import annotations

import math

REFERENCE_FRAMES = 544.33


def scaled_steps(base, frames, episodes):
    return int(math.ceil(base * (frames / episodes) / REFERENCE_FRAMES / 1000 - 1e-9)) * 1000


def checkpoint_steps(total, fractions=(0.6, 0.8)):
    """About 60 % and 80 % of the steps (rounded to 1000, short runs to 10) and the last step."""
    grid = 1000 if total >= 5000 else 10
    steps = {int(round(total * f / grid)) * grid for f in fractions} | {int(total)}
    return sorted(s for s in steps if 0 < s <= total)
