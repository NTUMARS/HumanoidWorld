"""Action MSE of the model that is being trained, measured every `eval_every` steps (protocol: metrics.py).

Each rank predicts its share of the cached queries with the live weights and the sums are added in one all-reduce, so
all ranks see the same numbers and take the same decision (monitor.py). Training is not affected: the train / eval mode
of every module and all random states are restored afterwards.

The first measurement must succeed: an error there is a setup problem (a missing camera, a wrong dimension) and stops
the run on all ranks. If a later one fails, the run goes on without further measurements, best checkpoint or early stop.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

from . import metrics
from .run import say

SEED = 1234


def world():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _sum_over_ranks(vector):
    """The element-wise sum, or None when the ranks disagree about the length (one of them failed in its setup)."""
    import torch.distributed as dist
    if world()[1] == 1:
        return vector
    device = 'cuda' if dist.get_backend() == 'nccl' else 'cpu'
    sizes = torch.tensor([len(vector), -len(vector)], dtype=torch.float64, device=device)
    dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
    if sizes[0].item() != -sizes[1].item():
        return None
    total = torch.from_numpy(vector).to(device=device, dtype=torch.float64)
    dist.all_reduce(total)
    return total.cpu().numpy()


@contextmanager
def _undisturbed(model):
    modes = [(m, m.training) for m in model.modules()]
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            yield
    finally:
        for module, training in modes:
            module.training = training
        np.random.set_state(numpy_state)
        random.setstate(python_state)


@contextmanager
def temporary_attributes(obj, **values):
    """Set attributes for the duration of a block."""
    missing = object()
    before = {k: obj.__dict__.get(k, missing) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield obj
    finally:
        for k, v in before.items():
            if v is missing:
                delattr(obj, k)
            else:
                setattr(obj, k, v)


class InLoop:
    """predict(batch) -> (B, >= 16, action_dim) raw action values for a list of queries, each a dict(episode, t, state,
    prompt, images {camera: (H, W, 3) uint8 RGB}, past_action, target, valid). prepare(queries), if given, is called
    once before the first prediction."""

    def __init__(self, cache, out, predict, prepare=None, cameras=None, monitor=None, every=250, batch=8, info=None):
        self.cache = metrics.Cache(cache)
        self.out, self.predict, self.prepare = Path(out), predict, prepare
        self.cameras = list(cameras or self.cache.meta['cameras'])
        self.monitor, self.every, self.batch = monitor, int(every), int(batch)
        self.info = dict(info or {})
        self.queries, self.measured, self.disabled = None, False, False

    def due(self, step):
        return not self.disabled and self.every > 0 and step > 0 and step % self.every == 0

    def _load(self):
        rank, size = world()
        missing = [c for c in self.cameras if c not in self.cache.meta['cameras']]
        if missing:
            raise KeyError(f'cameras {missing} are not in the MSE cache ({self.cache.meta["cameras"]})')
        order, count = {}, 0
        for e in self.cache.episodes:
            with np.load(self.cache.folder / f'ep_{e:06d}.npz') as z:
                for i, t in enumerate(z['query_t']):
                    if count % size == rank:
                        order.setdefault(e, []).append((i, int(t)))
                    count += 1
        queries = []
        for e, chosen in order.items():
            data = self.cache.episode(e)
            for i, t in chosen:
                target, valid = metrics.target_chunk(data['action'], t)
                queries.append(dict(episode=e, t=t, state=data['state'][t], prompt=self.cache.meta['prompts'][str(e)],
                                    images={c: data[f'img_{c}'][i] for c in self.cameras}, target=target, valid=valid,
                                    past_action=data['history'][max(0, t - metrics.HORIZON):t]))
        if self.prepare is not None:
            self.prepare(queries)
        self.queries = queries
        say(f'action MSE: {count} queries of {len(self.cache.episodes)} {self.cache.meta["split"]} episodes every '
            f'{self.every} steps')

    def _measure(self):
        rank = world()[0]
        if self.queries is None:
            self._load()
        acc = metrics.Accumulator(self.cache.divisor, self.cache.groups)
        for start in range(0, len(self.queries), self.batch):
            batch = self.queries[start:start + self.batch]
            seed = SEED + 1000 * rank + start
            torch.default_generator.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
            with torch.no_grad():
                predicted = np.asarray(self.predict(batch), np.float64)
            if predicted.ndim != 3 or len(predicted) != len(batch) or predicted.shape[1] < metrics.HORIZON \
                    or predicted.shape[2] != len(acc.std):
                raise ValueError(f'prediction {predicted.shape}, expected ({len(batch)}, >= {metrics.HORIZON}, '
                                 f'{len(acc.std)})')
            for q, p in zip(batch, predicted):
                acc.add(q['episode'], p[:metrics.HORIZON], q['target'], q['valid'])
        return acc

    def evaluate(self, step, model):
        """Measure at `step`; returns the Decision of the monitor (None without a monitor or after a failure)."""
        step, begin, error = int(step), time.time(), ''
        if self.monitor is not None and self.monitor.last_step == 0:
            restored = self.monitor.replay(self.out, before=step)
            if restored:
                say(f'action MSE: continuing after {restored} earlier measurements, lowest {self.monitor.lowest}')
        acc = metrics.Accumulator(self.cache.divisor, self.cache.groups)
        try:
            with _undisturbed(model):
                acc = self._measure()
        except Exception as e:  # noqa: BLE001 - reported on every rank below
            error = f'{type(e).__name__}: {e}'
            print(f'[hb] action MSE failed on rank {world()[0]} at step {step}\n{traceback.format_exc()}',
                  file=sys.stderr, flush=True)
        total = _sum_over_ranks(np.append(acc.to_vector(self.cache.episodes), float(bool(error))))
        if total is None or total[-1] > 0:
            if not self.measured:
                raise RuntimeError(f'the first action MSE failed ({error or "on another rank"})')
            self.disabled = True
            self._write(dict(step=step, error=error or 'failed on another rank'))
            say(f'action MSE switched off at step {step}: {error or "failed on another rank"}')
            return None
        self.measured = True
        result = acc.from_vector(total[:-1], self.cache.episodes).result()
        record = dict(step=step, split=self.cache.meta['split'], seconds=round(time.time() - begin, 1), **self.info,
                      **result)
        self._write(record)
        groups = ', '.join(f'{k} {v["nmse"]:.4f}' for k, v in result['groups'].items())
        say(f'step {step}: action nMSE {result["nmse"]:.4f} ({groups}), {record["seconds"]} s')
        return self.monitor.update(step, result['nmse']) if self.monitor is not None else None

    def _write(self, record):
        if world()[0] == 0:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')


def from_run(run, predict, prepare=None, info=None):
    """The InLoop and Monitor described by the run settings (training/train.py)."""
    from .monitor import Monitor
    monitor = Monitor(run['save_steps'], run['max_steps'], run['warmup_steps'], run['patience'], run['early_stop'])
    return InLoop(run['mse_cache'], Path(run['out']) / 'inloop_mse.jsonl', predict, prepare, run['cameras'], monitor,
                  run['eval_every'], run['eval_batch'], info)
