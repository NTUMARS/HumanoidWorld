"""Validate an A3 model action chunk before sending it to the controller."""
import numpy as np


def checked_action(output, metadata, requested, width):
    horizon = int(metadata['execution_steps'])
    if requested < 1 or horizon < 1:
        raise ValueError('action request and policy execution horizon must be positive')
    rows = min(requested, horizon)
    action = np.asarray(output['action'][:rows], dtype=np.float32)
    if action.shape != (rows, width) or not np.isfinite(action).all():
        raise ValueError(f'invalid or non-finite policy action: shape={action.shape}')
    return action
