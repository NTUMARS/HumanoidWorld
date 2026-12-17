"""Write the queries of the in-training action MSE (metrics.py) of one dataset to disk.

Held-out episodes are used when the dataset has episodes that are not trained on, else 10 evenly spaced training
episodes; the split is recorded in meta.json. With the second kind, the MSE measures the fit to seen data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics
from .data import ACTION_GROUPS, close_view, open_view


def choose_episodes(source, limit=metrics.MAX_EPISODES):
    split, pool = ('held_out', source.held_out) if source.held_out else ('train', source.episodes)
    index = sorted({int(round(i)) for i in np.linspace(0, len(pool) - 1, min(limit, len(pool)))})
    return split, [pool[i] for i in index]


def decode(path, frames, length):
    """The given frames of a video as (N, H, W, 3) uint8 RGB."""
    import av
    wanted, out, count = set(frames), [], 0
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            if count in wanted:
                out.append(frame.to_ndarray(format='rgb24'))
            count += 1
    if count != length:
        raise ValueError(f'{path}: {count} video frames, {length} data rows')
    return np.stack(out)


def baselines(cache):
    """nMSE of two trivial predictions, to judge the numbers of a model against."""
    with np.load(cache.folder / 'stats.npz') as z:
        mean = z['action_mean']
    out = {}
    for name in ('train_mean', 'hold_last_action'):
        acc = metrics.Accumulator(cache.divisor, cache.groups)
        for e in cache.episodes:
            action = cache.episode(e)['action'].astype(np.float64)
            for t in metrics.queries(len(action)):
                row = action[t - 1] if name == 'hold_last_action' and t else mean
                acc.add(e, np.repeat(row[None], metrics.HORIZON, 0), *metrics.target_chunk(action, t))
        out[name] = acc.result()['nmse']
    return out


def build(source, out, rebuild=False):
    out = Path(out)
    split, episodes = choose_episodes(source)
    staging, receipt = open_view(out, source, rebuild, kind='mse_cache', split=split, eval_episodes=episodes)
    if staging is None:
        return receipt
    train = source.lowdim()
    action, state = train['action'].astype(np.float64), train['state'].astype(np.float64)
    np.savez(staging / 'stats.npz', action_mean=action.mean(0), action_std=action.std(0), state_mean=state.mean(0),
             state_std=state.std(0))
    rows = source.lowdim(episodes)
    prompts = {}
    import pyarrow.parquet as pq
    for e, start, length in zip(episodes, rows['starts'], rows['lengths']):
        span = slice(int(start), int(start + length))
        index = np.unique(pq.read_table(source.dataset.parquet(e), columns=['task_index'])
                          .column('task_index').to_numpy())
        if len(index) != 1:
            raise ValueError(f'episode {e} has {len(index)} instructions')
        prompts[str(e)] = source.dataset.tasks[int(index[0])]
        frames = metrics.queries(int(length))
        arrays = dict(state=rows['state'][span], action=rows['action'][span], history=rows['history'][span],
                      query_t=np.asarray(frames))
        for camera in source.cameras:
            arrays[f'img_{camera}'] = decode(source.dataset.video(e, camera), frames, int(length))
        np.savez_compressed(staging / f'ep_{e:06d}.npz', **arrays)
        print(f'mse cache: episode {e}, {len(frames)} queries', flush=True)
    meta = dict(split=split, episodes=episodes, cameras=list(source.cameras), prompts=prompts,
                groups=ACTION_GROUPS[source.contract.action_dim], state_dim=source.contract.state_dim,
                action_dim=source.contract.action_dim, horizon=metrics.HORIZON, stride=metrics.STRIDE)
    from .data import write_json
    write_json(staging / 'meta.json', meta)
    meta['trivial_nmse'] = baselines(metrics.Cache(staging))
    write_json(staging / 'meta.json', meta)
    return close_view(staging, out, receipt)
