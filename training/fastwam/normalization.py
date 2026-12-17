"""Statistics for FastWAM's min / max normalizer that do not blow up the jitter of an unused hand.

FastWAM maps the training [min, max] of every value with a range of at least 1e-4 to [-1, 1]. The measured joints of a
hand that the expert never used have ranges of 1e-4 to 1e-3, so a deviation of 0.001 at deployment would be multiplied
by 2,000 to 14,000 (training/README.md). These rules, the ones of `evaluation/baselines/normalization.py`, replace the bounds
of the hand and gravity values:

* a hand value that moves in the training data uses its physical range (Inspire [0, 1], Sharpa joint limits);
* a hand or gravity value with a training range below 0.02 is a constant: the state input is (value - training mean),
  which is not scaled up, and the action output is the training mean.

Body joints and the SONIC motion token keep FastWAM's own bounds. The changed statistics are saved as the run's
dataset_stats.json, so deployment applies them without any further code.
"""
from __future__ import annotations

import numpy as np

CONSTANT_RANGE = 0.02
# Half width of the interval given to an action value that never changes. FastWAM passes a value through unscaled when
# its range is below 1e-4, so the interval must be clearly wider than that in float32: with 5e-5 the range around 1.0
# (an idle hand held open) is 0.99957e-4 and the model's raw output noise would reach the robot.
CONSTANT_HALF_WIDTH = 1e-4
# a command that does change, but by less than CONSTANT_RANGE, must stay inside [-1, 1]
NEARLY_CONSTANT_HALF_WIDTH = 0.02


def new_bounds(side, kind, physical, low, high, mean):
    """(min, max, rule) for one value, or None to keep the data's."""
    if kind == 'hand' or (kind == 'gravity' and side == 'state'):
        if high - low < CONSTANT_RANGE:
            if side == 'state':
                return mean, mean, 'constant'
            half = CONSTANT_HALF_WIDTH if high - low < 1e-6 else NEARLY_CONSTANT_HALF_WIDTH
            return mean - half, mean + half, 'constant'
        if kind == 'hand':
            return physical[0], physical[1], 'physical range'
    return None


def apply(stats, layout):
    """Change global_min / global_max of FastWAM dataset statistics in place; returns the list of changes."""
    changes = []
    for side in ('state', 'action'):
        entry = stats[side]['default']
        low, high, mean = (np.asarray(entry[k], np.float64).reshape(-1).copy()
                           for k in ('global_min', 'global_max', 'global_mean'))
        if len(low) != len(layout[side]):
            raise ValueError(f'{side}: statistics of {len(low)} values, the layout has {len(layout[side])}')
        for i, value in enumerate(layout[side]):
            bounds = new_bounds(side, value['kind'], value['range'], low[i], high[i], mean[i])
            if bounds is not None:
                changes.append(dict(side=side, dim=i, name=value['name'], rule=bounds[2], data=[low[i], high[i]],
                                    used=list(bounds[:2])))
                low[i], high[i] = bounds[:2]
        for key, values in (('global_min', low), ('global_max', high)):
            old = entry[key]
            entry[key] = old.new_tensor(values).reshape(old.shape) if hasattr(old, 'new_tensor') else values.tolist()
    return changes
