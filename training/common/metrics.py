"""Open-loop action error on recorded episodes, the same protocol for every model.

* Query frames t = 0, 16, 32, ... over the whole episode.
* The model sees the observation at t as it would at deployment (cameras, raw state, instruction), without
  augmentation, and its first 16 predicted action rows are compared with the recorded rows t .. t+15. Rows past the end
  of the episode are not scored.
* nMSE: the squared error after dividing each action value by its standard deviation over the training frames. The
  divisor is at least 5 % of the median standard deviation, and a value that never changes in the training data (an idle
  hand, for example) is left out of the nMSE; its raw error is reported under `const_dims`. Without these two rules a
  nearly constant value would dominate the metric, for the reason explained in training/README.md.

This is an offline measure. It shows whether training still makes progress; it is not a success rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HORIZON = 16
STRIDE = 16
MAX_EPISODES = 10
STD_FLOOR_FRACTION = 0.05
CONST_STD = 1e-6


def queries(length):
    return list(range(0, length, STRIDE))


def target_chunk(action, t, horizon=HORIZON):
    index = np.arange(t, t + horizon)
    valid = index < len(action)
    return action[np.minimum(index, len(action) - 1)], valid


def divisor(std):
    """Per-value divisor of the nMSE; infinity marks a value that is constant over the training data."""
    std = np.asarray(std, dtype=np.float64)
    out = np.maximum(std, STD_FLOOR_FRACTION * float(np.median(std)))
    out[std < CONST_STD] = np.inf
    return out


class Cache:
    """The evaluation queries written by mse_cache.py: meta.json, stats.npz and one ep_NNNNNN.npz per episode."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / 'meta.json').read_text(encoding='utf-8'))
        self.groups = {k: tuple(v) for k, v in self.meta['groups'].items()}
        self.episodes = [int(e) for e in self.meta['episodes']]
        with np.load(self.folder / 'stats.npz') as z:
            self.divisor = divisor(z['action_std'])

    def episode(self, index):
        with np.load(self.folder / f'ep_{index:06d}.npz') as z:
            return {k: z[k] for k in z.files}


class Accumulator:
    """Sums of squared and absolute errors over the valid rows (float64)."""

    def __init__(self, std, groups, horizon=HORIZON):
        self.std, self.groups, self.horizon = np.asarray(std, np.float64), groups, horizon
        self.live = np.isfinite(self.std)
        dims = len(self.std)
        self.sq_raw, self.abs_raw, self.sq_norm = np.zeros(dims), np.zeros(dims), np.zeros(dims)
        self.rows = 0
        self.step_sq, self.step_rows = np.zeros(horizon), np.zeros(horizon)
        self.per_episode = {}

    def add(self, episode, predicted, target, valid):
        predicted, target = np.asarray(predicted, np.float64), np.asarray(target, np.float64)
        valid = np.asarray(valid, bool)
        if predicted.shape != target.shape:
            raise ValueError(f'prediction {predicted.shape}, target {target.shape}')
        if not np.isfinite(predicted[valid]).all():
            raise FloatingPointError('non-finite prediction')
        error = (predicted - target)[valid]
        scaled = np.where(self.live, error / np.where(self.live, self.std, 1.0), 0.0)
        self.sq_raw += (error ** 2).sum(0)
        self.abs_raw += np.abs(error).sum(0)
        self.sq_norm += (scaled ** 2).sum(0)
        self.rows += int(valid.sum())
        steps = np.nonzero(valid)[0]
        self.step_sq[steps] += (scaled ** 2).sum(1)
        self.step_rows[steps] += 1
        entry = self.per_episode.setdefault(int(episode), [0.0, 0])
        entry[0] += float((scaled ** 2).sum())
        entry[1] += int(valid.sum()) * int(self.live.sum())

    # -- one flat vector, so that the partial sums of all ranks are added in a single all-reduce
    def to_vector(self, episodes):
        pairs = [self.per_episode.get(int(e), (0.0, 0)) for e in episodes]
        return np.concatenate([self.sq_raw, self.abs_raw, self.sq_norm, [self.rows], self.step_sq, self.step_rows,
                               [p[0] for p in pairs], [p[1] for p in pairs]])

    def from_vector(self, vector, episodes):
        dims, h, n = len(self.std), self.horizon, len(episodes)
        parts = np.split(np.asarray(vector, np.float64),
                         np.cumsum([dims, dims, dims, 1, h, h, n]))
        self.sq_raw, self.abs_raw, self.sq_norm = parts[0], parts[1], parts[2]
        self.rows = int(round(parts[3][0]))
        self.step_sq, self.step_rows = parts[4], parts[5]
        self.per_episode = {int(e): [float(s), int(round(c))] for e, s, c in zip(episodes, parts[6], parts[7]) if c > 0}
        return self

    def result(self):
        live, count, rows = self.live, max(int(self.live.sum()), 1), max(self.rows, 1)
        out = dict(rows=self.rows, dims_scored=int(live.sum()),
                   nmse=float(self.sq_norm[live].sum() / (rows * count)),
                   mse_raw=float(self.sq_raw[live].sum() / (rows * count)),
                   mae_raw=float(self.abs_raw[live].sum() / (rows * count)), groups={},
                   nmse_by_step=(self.step_sq / np.maximum(self.step_rows, 1) / count).tolist())
        for name, (a, b) in self.groups.items():
            k = int(live[a:b].sum())
            if k:
                out['groups'][name] = dict(nmse=float(self.sq_norm[a:b][live[a:b]].sum() / (rows * k)),
                                           mse_raw=float(self.sq_raw[a:b][live[a:b]].sum() / (rows * k)))
        constant = ~live
        if constant.any():
            k = int(constant.sum())
            out['const_dims'] = dict(dims=np.nonzero(constant)[0].tolist(),
                                     rms_raw=float(np.sqrt(self.sq_raw[constant].sum() / (rows * k))),
                                     mae_raw=float(self.abs_raw[constant].sum() / (rows * k)))
        out['nmse_per_episode'] = {e: s / max(c, 1) for e, (s, c) in sorted(self.per_episode.items())}
        return out
