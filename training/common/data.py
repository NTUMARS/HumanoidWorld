"""Reading a benchmark dataset for the large-model adapters.

The columns that form the policy state and the action are the contracts of `evaluation/baselines/data.py`, so every
model of this repository is trained on the same values in the same order. Nothing here modifies the downloaded data:
each adapter writes its own small "view" (metadata, and parquet files where the model needs merged columns) and links
the original videos.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from evaluation.baselines.data import CONTRACTS, LeRobotDataset, load_lowdim, parse_episodes
from evaluation.baselines.normalization import dim_layout

G1_BODY_JOINTS = (
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint',
    'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint',
    'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint',
    'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint')
SCALARS = ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')
# Parts of the action vector the in-training MSE also reports separately
ACTION_GROUPS = {76: {'motion_token': (0, 64), 'hands': (64, 76)},
                 75: {'body_target': (0, 31), 'hands': (31, 75)},
                 82: {'body_target': (0, 31), 'hands': (31, 75), 'planner': (75, 82)}}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def write_json(path, value):
    """Atomic: a reader on another node never sees half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def link(source, target):
    """Symbolic link (a copy on file systems without links)."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(Path(source).resolve(), target)
    except OSError:
        shutil.copy2(source, target)


def column_names(feature, width):
    names = feature.get('names')
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    return list(names) if isinstance(names, (list, tuple)) and len(names) == width else None


class Source:
    """A dataset directory, the contract it is read through and the episodes used for training.

    The upstream loaders address episodes by position, so the training episodes must be the first N of the dataset
    ('0:100'); later episodes are never trained on and serve as the held-out split of the in-training MSE.
    """

    def __init__(self, root, contract, episodes=None):
        self.dataset = LeRobotDataset(root)
        self.contract = CONTRACTS[contract] if isinstance(contract, str) else contract
        self.info = self.dataset.info
        self.features = self.info['features']
        self.cameras = tuple(self.contract.cameras)
        self.recorded = sorted(self.dataset.lengths)
        if self.recorded != list(range(len(self.recorded))):
            raise ValueError(f'{self.dataset.root}: episode indices are not 0..{len(self.recorded) - 1}')
        self.episodes = parse_episodes(episodes, self.recorded)
        if self.episodes != list(range(len(self.episodes))):
            raise ValueError(f'episodes {episodes!r}: the large-model loaders need the first N episodes (e.g. 0:100)')
        self.dataset.check_contract(self.contract, self.cameras)
        self._check_names()

    def _check_names(self):
        """Joint order by name: a dataset exported in another order would train without any error message."""
        state = column_names(self.features['observation.state'], int(self.features['observation.state']['shape'][0]))
        if state is None:
            print(f'WARNING {self.dataset.root}: observation.state has no joint names; the order is not checked',
                  flush=True)
        elif self.contract.robot == 'g1':
            if tuple(state[:29]) != G1_BODY_JOINTS:
                raise ValueError(f'{self.dataset.root}: observation.state[0:29] are not the 29 G1 body joints in the '
                                 f'benchmark order: {state[:29]}')
        else:
            for column, start, end in (('action.body_target', 0, 31), ('action.hands', 31, 75)):
                names = column_names(self.features[column], end - start)
                if names is not None and names != state[start:end]:
                    raise ValueError(f'{column} names differ from observation.state[{start}:{end}]')

    @property
    def frames(self):
        return sum(self.dataset.lengths[e] for e in self.episodes)

    @property
    def held_out(self):
        return self.recorded[len(self.episodes):]

    def lowdim(self, episodes=None):
        return load_lowdim(self.dataset, self.contract, self.episodes if episodes is None else list(episodes))

    def names(self, side):
        """A readable name for every value of the contract's `state` or `action` vector."""
        out = []
        for column, start, end in getattr(self.contract, side):
            width = int(np.prod(self.features[column]['shape']))
            names = column_names(self.features[column], width) or [str(i) for i in range(width)]
            prefix = '' if column == 'observation.state' else column.split('.', 1)[-1] + '.'
            out += [prefix + str(n) for n in names[start:end]]
        return out

    def locate(self, side, start, end):
        """(column, first, last) of the values [start, end) of the contract vector; they must share one column."""
        offset = 0
        for column, a, b in getattr(self.contract, side):
            if offset <= start and end <= offset + b - a:
                return column, a + start - offset, a + end - offset
            offset += b - a
        raise ValueError(f'{side}[{start}:{end}] of {self.contract.name} crosses a column boundary')

    def identity(self):
        """What a prepared view was built from; a view is reused only when this is unchanged."""
        return dict(source=str(self.dataset.root), contract=self.contract.name, cameras=list(self.cameras),
                    episodes=len(self.episodes), frames=self.frames, fps=self.dataset.fps,
                    info_sha256=sha256(self.dataset.root / 'meta/info.json'),
                    episodes_sha256=sha256(self.dataset.root / 'meta/episodes.jsonl'))


def open_view(out, source, rebuild=False, **extra):
    """(staging directory or None, receipt) for a view of `source` at `out`.

    None means that a finished view of the same data is there already. Otherwise write into the staging directory and
    call `close_view`, which moves it into place, so an interrupted preparation never looks finished."""
    out = Path(out)
    want = dict(source.identity(), **extra)
    receipt = out / 'view.json'
    if receipt.is_file() and not rebuild:
        have = json.loads(receipt.read_text(encoding='utf-8'))
        changed = sorted(k for k in want if have.get(k) != want[k])
        if changed:
            raise SystemExit(f'{out} was built from other data or settings ({", ".join(changed)} differ); pass '
                             '--rebuild to build it again')
        return None, have
    staging = out.with_name(out.name + '.partial')
    for old in (staging, out):
        if old.exists():
            shutil.rmtree(old)
    (staging / 'meta').mkdir(parents=True)
    return staging, want


def close_view(staging, out, receipt):
    write_json(Path(staging) / 'view.json', receipt)
    os.replace(staging, out)
    return receipt


def spans(root, contract, episodes=None):
    """Training range of every state and action value, from meta/episodes_stats.jsonl alone (no parquet, no video).

    Returns {'state': [row, ...], 'action': [row, ...]} with row = dict(dim, name, kind, min, max, mean, span). `kind`
    is 'body', 'hand', 'gravity', 'token' or 'other' (evaluation/baselines/normalization.py)."""
    root = Path(root)
    contract = CONTRACTS[contract] if isinstance(contract, str) else contract
    info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
    rows = {r['episode_index']: r['stats'] for r in read_jsonl(root / 'meta/episodes_stats.jsonl')}
    chosen = [rows[e] for e in parse_episodes(episodes, rows)]
    layout, out = dim_layout(contract, info['features']), {}
    for side in ('state', 'action'):
        values = []
        for column, start, end in getattr(contract, side):
            low, high, total, count = None, None, 0.0, 0
            for stats in chosen:
                if column not in stats:
                    raise KeyError(f'{root}: meta/episodes_stats.jsonl has no statistics of {column!r}')
                s = stats[column]
                mn, mx, mean = (np.ravel(np.asarray(s[k], np.float64))[start:end] for k in ('min', 'max', 'mean'))
                n = int(np.ravel(s['count'])[0])
                low = mn if low is None else np.minimum(low, mn)
                high = mx if high is None else np.maximum(high, mx)
                total, count = total + mean * n, count + n
            values += list(zip(low, high, total / count))
        out[side] = [dict(dim=i, name=d['name'], kind=d['kind'], column=d['column'], min=float(a), max=float(b),
                          mean=float(m), span=float(b - a)) for i, (d, (a, b, m)) in enumerate(zip(layout[side], values))]
    return out
