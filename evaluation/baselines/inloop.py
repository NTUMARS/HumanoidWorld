"""In-training open-loop action MSE of the baselines: every training measures it while it trains.

`install_cache` (train.py --inloop-cache, what training/train.py uses) runs the protocol of training/common/{metrics,inloop}.py
on a cache written by training/common/mse_cache.py. Per evaluation: the queries every 16
frames of the task's `heldout` episodes (`train10` when it has none), the first 16 predicted rows against the
recorded ones, nMSE over the training-frame std (constant dims excluded), batches of 8 queries seeded
1234 + 1000 rank + batch index, every HB_INLOOP_EVERY (250) steps; one json line per evaluation in
<run>/logs/inloop-mse.jsonl and `HB_INLOOP` lines in the log. Training RNG and module modes are restored after each.

The evaluated weights are the ones the run saves (the EMA). Inputs as at deployment: each camera resized like the
training cache (data.resize_frame), state44, and for FLASH the cached past actions (the up to 16 recorded rows before
the query: the eval protocol's `past_action`) through the same history rule as the adapter (runtime.BaselinePolicy).
Before the first step the cache is checked against the run's data: the cached state and action rows of every cached
episode that the run loaded must equal the run's rows bit for bit.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

from .data import resize_frame


def check_cache(folder, cached, lowdim, lowdim_loader=None):
    """The cached rows must equal this run's data bit for bit; returns the episodes that were compared."""
    def check(rows, what):
        done = []
        for ep in cached:
            if ep not in rows['episodes']:
                continue
            p = rows['episodes'].index(ep)
            s, n = int(rows['starts'][p]), int(rows['lengths'][p])
            with np.load(Path(folder) / f'ep_{ep:06d}.npz') as z:
                same = (np.array_equal(z['state'], rows['state'][s:s + n])
                        and np.array_equal(z['action'], rows['action'][s:s + n]))
            if not same:
                raise ValueError(f'MSE cache {folder}: episode {ep} differs from {what}')
            done.append(ep)
        return done

    checked = check(lowdim, 'the training data')
    if not checked and lowdim_loader is not None:
        # a held-out split: its episodes are not trained on, so they are checked against the same dataset read
        # through the same contract
        checked = check(lowdim_loader(list(cached)), "this run's dataset (held-out episodes)")
    if not checked:
        raise ValueError(f'{folder}: no cached episode is in this run\'s data: cannot check the cache')
    return checked


def install_cache(cache, run_dir, get_model, contract, cameras, hw, lowdim, policy_name, lowdim_loader=None):
    """The same measurement with the code and the cache of training/common."""
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.append(root)
    import torch
    from training.common.inloop import InLoop
    predict = predictor(get_model, contract, cameras, hw, policy_name)
    # InLoop seeds torch before every batch; the policies take that seed for their own generator
    loop = InLoop(cache, Path(run_dir) / 'logs' / 'inloop-mse.jsonl', lambda batch: predict(batch, torch.initial_seed()),
                  cameras=list(cameras), every=int(os.environ.get('HB_INLOOP_EVERY', '250')),
                  info=dict(weights='ema', policy=policy_name))
    meta = loop.cache.meta
    if (meta['state_dim'], meta['action_dim']) != (contract.state_dim, contract.action_dim):
        raise ValueError(f'{cache}: {meta["state_dim"]}/{meta["action_dim"]} values, the contract {contract.name} has '
                         f'{contract.state_dim}/{contract.action_dim}')
    loop.info['cache_checked_episodes'] = check_cache(cache, loop.cache.episodes, lowdim, lowdim_loader)
    return loop


def predictor(get_model, contract, cameras, hw, policy_name):
    """predict(queries, seed) -> raw actions of the weights `get_model()` returns, with the inputs of deployment."""
    import torch

    def predict(batch, seed):
        model = get_model()
        device = next(model.parameters()).device
        frames = np.stack([np.stack([resize_frame(q['images'][c], hw) for c in cameras]) for q in batch])
        images = torch.from_numpy(frames).to(device).permute(0, 1, 4, 2, 3).float().div_(255.)
        state = torch.from_numpy(np.stack([q['state'] for q in batch]).astype(np.float32)).to(device)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        extra = ()
        if policy_name == 'flash':
            from .flash import history_rows
            span, hist, has = model.history_span, [], []
            for q in batch:
                past = np.asarray(q['past_action'], np.float32).reshape(-1, contract.action_dim)
                rows = np.zeros((max(span, len(past)), contract.action_dim), np.float32)
                valid = np.zeros(len(rows), bool)
                if len(past):
                    rows[-len(past):], valid[-len(past):] = past, True
                h, ok = history_rows(rows[-span:], valid[-span:], model.stride, model.n_history,
                                     first_row=model.first_history_row(q['state']))  # 'frame0': h0 at t = 0
                hist.append(h)
                has.append(ok)
            extra = (torch.from_numpy(np.stack(hist)).to(device), torch.tensor(has, device=device))
        kwargs = {}
        if getattr(model, 'lead_rows', 0):  # the ODE policies start from the executed row before (BOS without one)
            prev = [np.asarray(q.get('past_action', ()), np.float32).reshape(-1, contract.action_dim) for q in batch]
            kwargs = dict(previous=torch.from_numpy(np.stack([p[-1] if len(p) else np.zeros(contract.action_dim,
                                                                                             np.float32)
                                                              for p in prev])).to(device),
                          has_previous=torch.tensor([len(p) > 0 for p in prev], device=device))
        pred, _ = model.predict(images, state, *extra, generator=generator, **kwargs)
        return pred.float().cpu().numpy()

    return predict
