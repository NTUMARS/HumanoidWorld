"""Seeded random streams for the augmentation (evaluation/augmentation/transforms.py).

The stream of a process is derived from the training seed, the seed torch gave this process or DataLoader worker, the
global rank and the worker id. A rerun with the same seed and the same GPU / worker layout therefore draws the same
augmentations; another layout draws others.
"""
from __future__ import annotations

import os

import numpy as np
import torch

_state = {'pid': None, 'rng': None, 'calls': 0}


def _entropy(seed):
    info = torch.utils.data.get_worker_info()
    worker = 0 if info is None else info.id + 1
    return [int(seed), torch.initial_seed() % (2 ** 63), int(os.environ.get('RANK', '0')), worker]


def _enter():
    if _state['pid'] != os.getpid():  # first use, or the first use in a forked DataLoader worker
        _state.update(pid=os.getpid(), rng=None, calls=0)


def worker_rng(seed) -> np.random.Generator:
    """One generator per process."""
    _enter()
    if _state['rng'] is None:
        _state['rng'] = np.random.default_rng(_entropy(seed))
    return _state['rng']


def sample_rng(seed, index=0) -> np.random.Generator:
    """A new generator per call (loaders that retry or prefetch samples keep no shared generator)."""
    _enter()
    _state['calls'] += 1
    return np.random.default_rng([*_entropy(seed), int(index) & 0xFFFFFFFF, _state['calls']])
