"""A LeRobot v2.1 view with one state column and one action column (Psi-Zero and FastWAM read one of each).

<view>/data        new parquet files: timestamp, frame_index, episode_index, index, task_index,
                   `observation.state` (the contract's state vector) and `action` (its action vector), both float32
<view>/videos      links to the original videos of the contract's cameras
<view>/meta        rewritten info / episodes / statistics, plus
                   policy_stats.json  min / max / mean / std / q01 / q99 of both columns over the training frames
                   policy_layout.json kind, name and physical range of every value (evaluation/baselines/normalization.py)
"""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from evaluation.baselines.normalization import dim_layout

from .data import SCALARS, close_view, link, open_view, read_jsonl, write_json, write_jsonl

STATE, ACTION = 'observation.state', 'action'
TIMESTAMP_TOLERANCE = 1e-4  # LeRobot refuses a frame whose timestamp is further from frame_index / fps


def _episode_stats(x):
    return dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist(),
                count=[len(x)])


def _vectors(x):
    import pyarrow as pa
    x = np.ascontiguousarray(x, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), x.shape[1])


def build(source, out, rebuild=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    staging, receipt = open_view(out, source, rebuild, kind='merged')
    if staging is None:
        return receipt
    data, info = source.dataset, dict(source.info)
    videos = {c: f'observation.images.{c}' for c in source.cameras}
    n = len(source.episodes)
    rows = source.lowdim()
    recorded = {r['episode_index']: r['stats'] for r in read_jsonl(data.root / 'meta/episodes_stats.jsonl')}
    kept, stats_rows, rewritten = (*SCALARS, *videos.values()), [], 0
    for e, start, length in zip(source.episodes, rows['starts'], rows['lengths']):
        span = slice(int(start), int(start + length))
        state, action = rows['state'][span], rows['action'][span]
        table = pq.read_table(data.parquet(e), columns=list(SCALARS))
        columns = {k: table.column(k).combine_chunks() for k in SCALARS}
        time = np.arange(len(state)) / data.fps
        if np.abs(columns['timestamp'].to_numpy(zero_copy_only=False) - time).max() > TIMESTAMP_TOLERANCE:
            columns['timestamp'] = pa.array(time.astype(np.float32))  # the videos have a constant frame rate
            rewritten += 1
        target = staging / data.parquet(e).relative_to(data.root)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({**columns, STATE: _vectors(state), ACTION: _vectors(action)}), target)
        for c in videos:
            link(data.video(e, c), staging / data.video(e, c).relative_to(data.root))
        stats = {k: v for k, v in recorded[e].items() if k in kept}
        stats_rows.append(dict(episode_index=e, stats={**stats, STATE: _episode_stats(state),
                                                       ACTION: _episode_stats(action)}))
    if rewritten:
        print(f'{out}: timestamps of {rewritten} episodes were replaced by frame_index / fps', flush=True)

    names = {STATE: source.names('state'), ACTION: source.names('action')}
    features = {k: info['features'][k] for k in kept}
    features.update({k: dict(dtype='float32', shape=[len(v)], names=v) for k, v in names.items()})
    info.update(features=features, total_episodes=n, total_frames=source.frames, total_videos=n * len(videos),
                total_chunks=(n - 1) // int(info['chunks_size']) + 1, splits={'train': f'0:{n}'})
    meta = staging / 'meta'
    write_json(meta / 'info.json', info)
    write_jsonl(meta / 'episodes.jsonl', [r for r in read_jsonl(data.root / 'meta/episodes.jsonl')
                                          if r['episode_index'] < n])
    write_jsonl(meta / 'episodes_stats.jsonl', stats_rows)
    shutil.copyfile(data.root / 'meta/tasks.jsonl', meta / 'tasks.jsonl')
    policy_stats = {}
    for key, values in ((STATE, rows['state']), (ACTION, rows['action'])):
        q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
        policy_stats[key] = dict(_episode_stats(values), q01=q01.tolist(), q99=q99.tolist(), names=names[key])
    write_json(meta / 'policy_stats.json', policy_stats)
    write_json(meta / 'policy_layout.json', dim_layout(source.contract, source.features))
    return close_view(staging, Path(out), receipt)
