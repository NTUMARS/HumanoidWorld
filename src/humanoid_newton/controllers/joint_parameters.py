"""Resolve finite joint parameters by explicit regular-expression matching."""
import re

import numpy as np


def named_values(patterns, names, *, default=None):
    values = []
    for name in names:
        matches = [value for pattern, value in patterns.items() if re.fullmatch(pattern, name)]
        if len(matches) > 1 or (not matches and default is None):
            raise ValueError(f'Missing or ambiguous parameter: {name}')
        values.append(matches[0] if matches else default)
    result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite joint parameters')
    return result
