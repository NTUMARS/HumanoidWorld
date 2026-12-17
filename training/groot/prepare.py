"""A GR00T view of a benchmark dataset: the original parquet and video files (linked) plus rewritten metadata.

GR00T addresses values by column and range in meta/modality.json. It is generated here from the contract, so the joint
order is the checked one and the action hands are the columns the contract names. The normalization statistics are then
computed by GR00T's own gr00t/data/stats.py.
"""
from __future__ import annotations

from pathlib import Path
import shutil

from training.common.data import SCALARS, close_view, link, open_view, read_jsonl, write_json, write_jsonl
from training.groot.layout import ACTION, STATE


def modality(source):
    contract = source.contract

    def groups(side, layout):
        out = {}
        for name, (start, end) in layout.items():
            column, first, last = source.locate(side, start, end)
            out[name] = dict(original_key=column, start=first, end=last)
        return out

    return dict(state=groups('state', STATE[contract.robot]), action=groups('action', ACTION[contract.action_dim]),
                video={c: dict(original_key=f'observation.images.{c}') for c in source.cameras},
                annotation={'human.task_description': dict(original_key='task_index')})


def build(source, out, compute_statistics, rebuild=False):
    """compute_statistics(view) runs GR00T's statistics script (it needs the GR00T environment)."""
    staging, receipt = open_view(out, source, rebuild, kind='groot')
    if staging is None:
        return receipt
    data, info, contract = source.dataset, dict(source.info), source.contract
    videos = [f'observation.images.{c}' for c in source.cameras]
    for e in source.episodes:
        link(data.parquet(e), staging / data.parquet(e).relative_to(data.root))
        for c in source.cameras:
            link(data.video(e, c), staging / data.video(e, c).relative_to(data.root))
    # GR00T computes statistics of every low-dimensional feature listed here; list only the ones that are used
    used = {c for c, _, _ in (*contract.state, *contract.action)} | set(SCALARS) | set(videos)
    n = len(source.episodes)
    info.update(features={k: v for k, v in info['features'].items() if k in used}, total_episodes=n,
                total_frames=source.frames, total_videos=n * len(videos), splits={'train': f'0:{n}'},
                total_chunks=(n - 1) // int(info['chunks_size']) + 1)
    write_json(staging / 'meta/info.json', info)
    for name in ('episodes.jsonl', 'episodes_stats.jsonl'):
        rows = [r for r in read_jsonl(data.root / 'meta' / name) if r['episode_index'] < n]
        for r in rows:
            if 'stats' in r:
                r['stats'] = {k: v for k, v in r['stats'].items() if k in used}
        write_jsonl(staging / 'meta' / name, rows)
    shutil.copyfile(data.root / 'meta/tasks.jsonl', staging / 'meta/tasks.jsonl')
    write_json(staging / 'meta/modality.json', modality(source))
    compute_statistics(staging)
    if not (staging / 'meta/stats.json').is_file():
        raise SystemExit(f'{staging}: GR00T wrote no meta/stats.json')
    return close_view(staging, Path(out), receipt)
