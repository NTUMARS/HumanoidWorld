"""Training data of the baselines: a task's LeRobot v2.1 expert dataset read through a robot contract.

A contract names the cameras and which dataset columns form the policy state and the action rows, the same layouts
the registered GR00T / Psi0 checkpoints were trained on:

- `g1_sonic_dfx6` (G1 + INSPIRE, the evaluation/README.md interface; ego_view, chest): state44 =
  `observation.state[0:29]` body, measured `observation.inspire_{left,right}_hand_state`,
  `observation.projected_gravity`; action76 (`sonic_dfx6`) = `action.motion_token` 64 and the measured DFX6 of the
  same row (row 0 = the current opening);
- `h2_sharpa` (H2 + Sharpa, evaluation/runners/h2_sharpa_policy_eval.py; head, chest): state78 = `observation.state` 75,
  `observation.projected_gravity` 3; action75 = `action.body_target` 31, `action.hands` 44 (absolute targets);
- `h2_sharpa_planner` (H2 + Sharpa a14 v2, h2_policy_planner_eval.py; head, chest): state78; action82 = action75 +
  `action.planner` 7.

Frames: every camera's video is decoded once (PyAV), each frame resized with `resize_frame` (OpenCV INTER_AREA, the
same function the policy runtime applies to live frames) and stored as a uint8 memory map in a cache directory keyed by
the dataset, episodes, camera and size. A training sample is the frame t of an episode: the cameras and the state at t,
and the action rows t..t+horizon-1 (rows past the episode's end repeat its last row, as DextraVerse's windows).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

CACHE_VERSION = 1


@dataclass(frozen=True)
class Contract:
    name: str
    robot: str
    cameras: tuple
    state: tuple   # ((column, start, end), ...) concatenated in order
    action: tuple
    action_space: str | None = None  # the G1 evaluation interface's action space, if any
    body_dims: int = 0  # leading raw-radian body joint angles of the state (the augmentation perturbs these)
    # the executed rows a policy conditions on (FLASH's history, the ODE policies' row before t), when they are not the
    # action rows: g1_sonic_cmd trains on the commanded hands but conditions on the measured ones, as at deployment
    # (the interface's past_actions = the token sent + the measured DFX6)
    history: tuple | None = None

    @property
    def history_columns(self) -> tuple:
        return self.history if self.history is not None else self.action

    @property
    def state_dim(self) -> int:
        return sum(end - start for _, start, end in self.state)

    @property
    def action_dim(self) -> int:
        return sum(end - start for _, start, end in self.action)

    def to_dict(self, cameras=None) -> dict:
        out = dict(name=self.name, robot=self.robot, cameras=list(cameras or self.cameras),
                   state=[list(s) for s in self.state], action=[list(a) for a in self.action],
                   state_dim=self.state_dim, action_dim=self.action_dim, action_space=self.action_space,
                   body_dims=self.body_dims)
        if self.history is not None:
            out['history'] = [list(h) for h in self.history]
        return out


_G1_HANDS = (('observation.inspire_left_hand_state', 0, 6), ('observation.inspire_right_hand_state', 0, 6))
# the INSPIRE commands the expert sent (same [0, 1] DFX6 openings, same finger order; thumb pitch / yaw = the measured
# thumb bend / rotation). Every policy learns the commanded actions, hands included, never measured
# states (a closing hand stops on the object while its command keeps closing: b6 holds 0.13-0.34 tighter).
_G1_HAND_CMDS = (('teleop.inspire_left_hand_cmd', 0, 6), ('teleop.inspire_right_hand_cmd', 0, 6))
_G1_STATE = (('observation.state', 0, 29), *_G1_HANDS, ('observation.projected_gravity', 0, 3))
_H2_STATE = (('observation.state', 0, 75), ('observation.projected_gravity', 0, 3))
_H2_ACTION = (('action.body_target', 0, 31), ('action.hands', 0, 44))
# body_dims: G1 observation.state[0:29] are the 29 body joints; H2 observation.state[0:31] are legs 6+6, waist 3,
# head 2, arms 7+7 (docs/unitree_h2_sharpa.md), then the Sharpa hands.
CONTRACTS = {c.name: c for c in (
    Contract('g1_sonic_dfx6', 'g1', ('ego_view', 'chest'), _G1_STATE,
             (('action.motion_token', 0, 64), *_G1_HANDS), action_space='sonic_dfx6', body_dims=29),
    # the default G1 contract of every new training (the same sonic_dfx6 interface and 76 values)
    Contract('g1_sonic_cmd', 'g1', ('ego_view', 'chest'), _G1_STATE,
             (('action.motion_token', 0, 64), *_G1_HAND_CMDS), action_space='sonic_dfx6', body_dims=29,
             history=(('action.motion_token', 0, 64), *_G1_HANDS)),
    # A11: the left hand holds its measured pose; the right hand follows the recorded grasp target
    Contract('a11_grasp', 'g1', ('ego_view', 'chest'), _G1_STATE,
             (('action.motion_token', 0, 64), ('observation.inspire_left_hand_state', 0, 6),
              ('action.inspire_right_hand_target', 0, 6)), action_space='sonic_dfx6', body_dims=29,
             history=(('action.motion_token', 0, 64), *_G1_HANDS)),
    Contract('h2_sharpa', 'h2_sharpa', ('head', 'chest'), _H2_STATE, _H2_ACTION, body_dims=31),
    Contract('h2_sharpa_planner', 'h2_sharpa', ('head', 'chest'), _H2_STATE,
             (*_H2_ACTION, ('action.planner', 0, 7)), body_dims=31),
)}


def augmentation_module():
    """evaluation/augmentation: the augmentation shared by every model's training (imported on demand)."""
    evaluation = str(Path(__file__).resolve().parents[1])
    if evaluation not in sys.path:
        sys.path.insert(0, evaluation)
    import augmentation
    return augmentation


def resize_frame(frame: np.ndarray, hw) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (h, w, 3) uint8, OpenCV INTER_AREA (training cache and live frames alike)."""
    import cv2
    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f'expected an (H, W, 3) RGB frame, got {frame.shape}')
    h, w = int(hw[0]), int(hw[1])
    if frame.shape[:2] == (h, w):
        return frame
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


class LeRobotDataset:
    """A LeRobot v2.1 dataset directory (meta/info.json, meta/episodes.jsonl, data/, videos/)."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        if self.info.get('codebase_version') != 'v2.1':
            raise ValueError(f"{self.root}: LeRobot {self.info.get('codebase_version')}, expected v2.1")
        rows = [json.loads(line) for line in (self.root / 'meta/episodes.jsonl').read_text().splitlines() if line]
        self.lengths = {int(r['episode_index']): int(r['length']) for r in rows}
        tasks = [json.loads(line) for line in (self.root / 'meta/tasks.jsonl').read_text().splitlines() if line]
        self.tasks = {int(t['task_index']): t['task'] for t in tasks}
        self.fps = float(self.info['fps'])

    @property
    def name(self) -> str:
        """The dataset's folder name (its parent's for an export folder named `lerobot`)."""
        return self.root.parent.name if self.root.name == 'lerobot' else self.root.name

    def chunk(self, episode: int) -> int:
        return episode // int(self.info['chunks_size'])

    def parquet(self, episode: int) -> Path:
        return self.root / self.info['data_path'].format(episode_chunk=self.chunk(episode), episode_index=episode)

    def video(self, episode: int, camera: str) -> Path:
        return self.root / self.info['video_path'].format(episode_chunk=self.chunk(episode), episode_index=episode,
                                                          video_key=f'observation.images.{camera}')

    def check_contract(self, contract: Contract, cameras):
        features = self.info['features']
        for column, start, end in (*contract.state, *contract.action, *contract.history_columns):
            if column not in features:
                raise KeyError(f'{self.root.name}: no column {column!r} (contract {contract.name})')
            width = int(np.prod(features[column]['shape']))
            if end > width:
                raise ValueError(f'{column} has {width} values; the contract reads {start}:{end}')
        for camera in cameras:
            key = f'observation.images.{camera}'
            if features.get(key, {}).get('dtype') != 'video':
                raise KeyError(f'{self.root.name}: no video {key!r}')


def parse_episodes(spec: str | None, available) -> list:
    """'0:100', '0,3,7' or None (all), restricted to the dataset's episodes, sorted."""
    available = sorted(available)
    if not spec:
        return available
    chosen = set()
    for part in spec.split(','):
        if ':' in part:
            lo, hi = part.split(':')
            chosen.update(range(int(lo or 0), int(hi) if hi else available[-1] + 1))
        else:
            chosen.add(int(part))
    missing = sorted(chosen - set(available))
    if missing:
        raise ValueError(f'episodes not in the dataset: {missing[:10]}')
    return sorted(chosen)


def load_lowdim(dataset: LeRobotDataset, contract: Contract, episodes) -> dict:
    """State (N, state_dim) and action (N, action_dim) float32 of the episodes in order, plus each episode's start
    row, length and task text; `history` (N, action_dim) is the executed rows a policy conditions on (the action rows
    themselves unless the contract names other columns)."""
    import pyarrow.parquet as pq
    columns = sorted({c for c, _, _ in (*contract.state, *contract.action, *contract.history_columns)}
                     | {'frame_index', 'task_index'})
    states, actions, histories, starts, lengths, tasks, offset = [], [], [], [], [], set(), 0
    for episode in episodes:
        table = pq.read_table(dataset.parquet(episode), columns=columns)
        data = {c: np.asarray(table.column(c).to_pylist(), dtype=np.float64) for c in columns}
        n = len(data['frame_index'])
        if n != dataset.lengths[episode] or not np.array_equal(data['frame_index'], np.arange(n)):
            raise ValueError(f'episode {episode}: {n} rows / frame_index differ from episodes.jsonl')

        def pick(spec):
            return np.concatenate([data[c].reshape(n, -1)[:, s:e] for c, s, e in spec], axis=1).astype(np.float32)

        states.append(pick(contract.state))
        actions.append(pick(contract.action))
        if contract.history is not None:
            histories.append(pick(contract.history))
        tasks.update(dataset.tasks[int(i)] for i in np.unique(data['task_index']))
        starts.append(offset)
        lengths.append(n)
        offset += n
    state, action = np.concatenate(states), np.concatenate(actions)
    history = np.concatenate(histories) if contract.history is not None else action
    if not (np.isfinite(state).all() and np.isfinite(action).all() and np.isfinite(history).all()):
        raise ValueError('non-finite state or action values')
    return dict(state=state, action=action, history=history, starts=np.asarray(starts), lengths=np.asarray(lengths),
                episodes=list(episodes), tasks=sorted(tasks))


def statistics(lowdim: dict, rows: np.ndarray, quantiles: bool = False) -> dict:
    """min / max / mean / std of state and action over `rows`; with `quantiles` also their q01 / q99 (the ODE
    policies' normalization bounds, as ODE Policy's G1 port fits them)."""
    out = {}
    for key in ('state', 'action'):
        x = lowdim[key][rows].astype(np.float64)
        out[key] = dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist())
        if quantiles:
            q01, q99 = np.quantile(x, [0.01, 0.99], axis=0)
            out[key].update(q01=q01.tolist(), q99=q99.tolist())
    return out


# Columns recorded in physical [0, 1] (the INSPIRE DFX6 openings): the ODE policies normalize them with these fixed
# bounds instead of the data's, as ODE Policy's G1 port does.
UNIT_RANGE_COLUMNS = ('observation.inspire_left_hand_state', 'observation.inspire_right_hand_state',
                      'teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd')


def unit_range_dims(contract: Contract) -> dict:
    """{'state': [...], 'action': [...]}: the positions of the UNIT_RANGE_COLUMNS values in the contract's layouts."""
    out = {}
    for key, spec in (('state', contract.state), ('action', contract.action)):
        dims, offset = [], 0
        for column, start, end in spec:
            if column in UNIT_RANGE_COLUMNS:
                dims.extend(range(offset, offset + end - start))
            offset += end - start
        out[key] = dims
    return out


# History values that no observation measures (the G1 SONIC motion token: a latent): a FLASH 'frame0' history row
# takes a fixed value for them (flash.py, first_history)
LATENT_COLUMNS = ('action.motion_token',)


def _feature_names(features: dict, column: str):
    names = (features.get(column) or {}).get('names')
    width = int(np.prod(features[column]['shape'])) if column in features else 0
    return list(names) if isinstance(names, (list, tuple)) and len(names) == width else None


def first_history_layout(contract: Contract, features: dict) -> list:
    """For each value of the contract's history row, the index in the contract's state that measures it at the same
    frame, or -1 for a LATENT_COLUMNS value: the sources of FLASH's frame-0 history row (flash.first_history_row).

    A history column that is itself a state column (the measured G1 DFX6, state44[29:41]) maps onto it; any other
    (the H2 action75 targets body_target31 | hands44) is matched by joint name (meta/info.json `names`) to exactly one
    state value (H2: observation.state75; the matching of evaluation/runners/h2_sharpa_policy_eval.py `state_to_action`).
    A value with no unique match is an error: pass --flash first_history='"zero"' to train without it."""
    state_index, offset = {}, 0
    for column, start, end in contract.state:
        for j in range(start, end):
            state_index[(column, j)] = offset + j - start
        offset += end - start
    by_name = {}
    for column, start, end in contract.state:
        names = _feature_names(features, column)
        for j in range(start, end):
            if names is not None:
                by_name.setdefault(names[j], []).append(state_index[(column, j)])
    out = []
    for column, start, end in contract.history_columns:
        names = _feature_names(features, column)
        for j in range(start, end):
            if (column, j) in state_index:
                out.append(state_index[(column, j)])
            elif column in LATENT_COLUMNS:
                out.append(-1)
            else:
                hits = by_name.get(names[j], []) if names is not None else []
                if len(hits) != 1:
                    what = f'{column}[{j}]' + (f' ({names[j]!r})' if names is not None else ' (no names in info.json)')
                    raise ValueError(f'contract {contract.name}: history value {what} matches {len(hits)} state '
                                     "values by name; FLASH's frame-0 history needs exactly one")
                out.append(hits[0])
    return out


def first_history_start(lowdim: dict, layout, positions) -> list:
    """The fixed values of FLASH's frame-0 history row: for each -1 of `layout` the element-wise median of that value
    at the first frame of the episodes `positions` (the training episodes); 0 where the row reads the state."""
    first = lowdim['history'][lowdim['starts'][list(positions)]].astype(np.float64)
    median = np.median(first, axis=0)
    return [float(median[d]) if src < 0 else 0.0 for d, src in enumerate(layout)]


# -- frame cache --------------------------------------------------------------------------------------------------
def _decode_into(job):
    path, out_path, total, start, length, hw = job
    import av
    frames = np.memmap(out_path, dtype=np.uint8, mode='r+', shape=(total, hw[0], hw[1], 3))
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        for frame in container.decode(stream):
            if count < length:
                frames[start + count] = resize_frame(frame.to_ndarray(format='rgb24'), hw)
            count += 1
    frames.flush()
    del frames
    if count != length:
        raise ValueError(f'{path}: {count} video frames, {length} data rows')
    return length


def frame_cache(dataset: LeRobotDataset, lowdim: dict, cameras, hw, cache_root, workers=8) -> dict:
    """{camera: path of the (N, h, w, 3) uint8 memory map} for the episodes of `lowdim`, decoded once and reused."""
    from multiprocessing import get_context
    total = int(lowdim['lengths'].sum())
    paths = {}
    for camera in cameras:
        key = json.dumps(dict(version=CACHE_VERSION, root=str(dataset.root), episodes=lowdim['episodes'],
                              lengths=lowdim['lengths'].tolist(), camera=camera, hw=list(hw)), sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        folder = Path(cache_root).expanduser() / f'{dataset.name}_{camera}_{hw[0]}x{hw[1]}_{digest}'
        folder.mkdir(parents=True, exist_ok=True)
        out, meta = folder / 'frames.u8', folder / 'meta.json'
        if meta.exists() and json.loads(meta.read_text()).get('complete'):
            paths[camera] = out
            continue
        np.memmap(out, dtype=np.uint8, mode='w+', shape=(total, hw[0], hw[1], 3)).flush()
        jobs = [(dataset.video(e, camera), out, total, int(s), int(n), tuple(hw))
                for e, s, n in zip(lowdim['episodes'], lowdim['starts'], lowdim['lengths'])]
        with get_context('spawn').Pool(max(1, int(workers))) as pool:  # the caller may hold torch threads
            for done, _ in enumerate(pool.imap_unordered(_decode_into, jobs), 1):
                if done % 20 == 0 or done == len(jobs):
                    print(json.dumps(dict(event='frame_cache', camera=camera, episodes=done, of=len(jobs))),
                          flush=True)
        meta.write_text(json.dumps(dict(json.loads(key), frames=total, complete=True), indent=1))
        paths[camera] = out
    return paths


class ChunkDataset:
    """torch-style dataset of (images (n_cameras, h, w, 3) uint8, state (state_dim,), action (horizon, action_dim))
    over the frames of the selected episodes (positions into lowdim['episodes']). Memory maps open lazily per
    process (DataLoader workers).

    `body_dims` > 0 turns on the training augmentation (docs/augmentation.md, evaluation/augmentation): per item,
    the cached frames of all cameras get one augmentation call (one time step, no future targets) and the first
    `body_dims` state values the per-sample joint bias + noise; the action rows are never touched. 0 (evaluation,
    offline checks) returns the cached frames and the recorded state unchanged, deterministically.

    `lead` > 0 prepends that many rows before t to the action rows (lead + horizon rows, t-lead..t+horizon-1) and
    adds a fourth item, the rows' validity (lead + horizon,) float: 0 for a row before the episode's first or past its
    last (whose values repeat the nearest row); the ODE policies start from the row before t, or from their BOS where
    it is invalid, and leave invalid future rows out of the loss (policies.ODEPolicy).

    aug_seed (the training seed): an item asked for
    as (k, draw) (train.EpochSampler) is augmented with numpy default_rng([aug_seed, draw]), draw being its
    position in the run's sample stream: the same seed and step give the same augmentations whatever the worker count
    and across an interrupted run's --resume. A plain index k (the preflight) uses the per-worker stream
    default_rng([aug_seed, torch.initial_seed(), worker id]) of the runs trained before; None the shared worker_rng
    (pid + urandom: not reproducible)."""

    def __init__(self, lowdim: dict, frames: dict, cameras, hw, horizon: int, positions, body_dims: int = 0,
                 lead: int = 0, aug_seed=None):
        self.lowdim, self.paths, self.cameras, self.hw, self.horizon = lowdim, frames, list(cameras), tuple(hw), horizon
        self.positions, self.body_dims, self.lead = list(positions), int(body_dims), int(lead)
        self.aug_seed = aug_seed
        self._rng_key, self._rng_obj = None, None
        if self.body_dims:
            augmentation_module()  # asserts the spec version before any worker starts
        self.total = int(lowdim['lengths'].sum())
        index, begin, end = [], np.zeros(self.total, np.int64), np.zeros(self.total, np.int64)
        for p in positions:
            s, n = int(lowdim['starts'][p]), int(lowdim['lengths'][p])
            index.append(np.arange(s, s + n))
            begin[s:s + n] = s
            end[s:s + n] = s + n
        self.index, self.begin, self.end = np.concatenate(index), begin, end
        self._maps, self._pid = None, None

    def __len__(self):
        return len(self.index)

    def _frames(self):
        if self._maps is None or self._pid != os.getpid():
            self._maps = {c: np.memmap(self.paths[c], dtype=np.uint8, mode='r', shape=(self.total, *self.hw, 3))
                          for c in self.cameras}
            self._pid = os.getpid()
        return self._maps

    def rows(self, i: int) -> np.ndarray:
        return np.clip(np.arange(i - self.lead, i + self.horizon), self.begin[i], self.end[i] - 1)

    def valid(self, i: int) -> np.ndarray:
        rows = np.arange(i - self.lead, i + self.horizon)
        return ((rows >= self.begin[i]) & (rows < self.end[i])).astype(np.float32)

    def plain(self):
        """The same items without augmentation (the preflight's reference read)."""
        return ChunkDataset(self.lowdim, self.paths, self.cameras, self.hw, self.horizon, self.positions,
                            lead=self.lead)

    def _rng(self):
        if self.aug_seed is None or not self.body_dims:
            return None
        import torch
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        key = (os.getpid(), wid)
        if self._rng_key != key:
            self._rng_obj = np.random.default_rng([int(self.aug_seed), int(torch.initial_seed()), int(wid)])
            self._rng_key = key
        return self._rng_obj

    def _key(self, k):
        """(item index, augmentation rng) of a sampler key: (k, draw) or a plain k (class docstring)."""
        if isinstance(k, (tuple, list)):
            k, draw = k
            if self.aug_seed is not None and self.body_dims:
                return int(k), np.random.default_rng([int(self.aug_seed), int(draw)])
        return int(k), self._rng()

    def _observation(self, i: int, rng=None):
        """The cameras (n_cameras, h, w, 3) uint8 and the state of frame i, augmented when body_dims > 0."""
        import torch
        maps = self._frames()
        images = torch.from_numpy(np.stack([maps[c][i] for c in self.cameras]))
        state = self.lowdim['state'][i]
        if self.body_dims:
            augmentation = augmentation_module()
            images, _ = augmentation.augment_frames_uint8(images, rng=rng)
            state = augmentation.perturb_body(state, self.body_dims, rng=rng)
        return images, torch.from_numpy(np.asarray(state, dtype=np.float32))

    def __getitem__(self, k):
        import torch
        k, rng = self._key(k)
        i = int(self.index[k])
        images, state = self._observation(i, rng=rng)
        rows = self.rows(i)
        action = self.lowdim['action'][rows]
        if self.lead and self.lowdim.get('history') is not None and self.lowdim['history'] is not self.lowdim['action']:
            action = action.copy()  # the rows before t are executed rows (the contract's history columns)
            action[:self.lead] = self.lowdim['history'][rows[:self.lead]]
        item = images, state, torch.from_numpy(action)
        return (*item, torch.from_numpy(self.valid(i))) if self.lead else item


class FlashChunkDataset(ChunkDataset):
    """FLASH training items (evaluation/baselines/flash.py) over every frame of the selected episodes as the anchor:
    (images, state, poly, history, has_history[, dense, dense_valid]).

    - images, state: the anchor frame's cameras and state44, augmented as ChunkDataset when body_dims > 0;
    - poly (H_ext, action_dim): the action rows at `offsets` frames from the anchor (the polynomial's extended grid,
      `stride` frames apart), clamped to the episode (FLASH's edge padding);
    - history (n_history, action_dim), has_history: flash.history_rows over the `span` executed rows before the anchor
      (rows before the episode start invalid), the same function the adapter applies to past_actions; at the
      episode's first frame (no executed row) with `first` (flash.first_history_source of a 'frame0' FLASH) the
      frame-0 row flash.first_history_row(first, recorded state of that frame) replicated, has_history True (the
      recorded state, not the augmented one: history labels are never augmented); without it the zero start;
    - dense (rows, action_dim), dense_valid: the recorded 30 Hz rows from the anchor (offline check only).

    aug_seed: as ChunkDataset (the same seeded stream)."""

    def __init__(self, lowdim, frames, cameras, hw, positions, *, offsets, stride, n_history, rows, body_dims=0,
                 aug_seed=None, with_dense=False, first=None):
        super().__init__(lowdim, frames, cameras, hw, rows, positions, body_dims=body_dims)
        self.first = first
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.stride, self.n_history, self.n_rows = int(stride), int(n_history), int(rows)
        self.span = (self.n_history - 1) * self.stride + 1
        self.aug_seed, self.with_dense = aug_seed, bool(with_dense)
        start = np.zeros(self.total, np.int64)
        for p in positions:
            s, n = int(lowdim['starts'][p]), int(lowdim['lengths'][p])
            start[s:s + n] = s
        self.start = start

    def plain(self):
        return FlashChunkDataset(self.lowdim, self.paths, self.cameras, self.hw, self.positions, offsets=self.offsets,
                                 stride=self.stride, n_history=self.n_history, rows=self.n_rows,
                                 with_dense=self.with_dense, first=self.first)

    def __getitem__(self, k):
        import torch
        from .flash import first_history_row, history_rows
        k, rng = self._key(k)
        i = int(self.index[k])
        s0, e1 = int(self.start[i]), int(self.end[i])
        images, state = self._observation(i, rng=rng)
        action = self.lowdim['action']
        poly = action[np.clip(i + self.offsets, s0, e1 - 1)]
        past = i - self.span + np.arange(self.span)
        executed = self.lowdim.get('history', action)  # the measured hands under g1_sonic_cmd, as past_actions
        first = (first_history_row(self.first, self.lowdim['state'][s0]) if self.first is not None and i == s0
                 else None)
        history, has = history_rows(executed[np.maximum(past, s0)], past >= s0, self.stride, self.n_history,
                                    first_row=first)
        out = [images, state, torch.from_numpy(np.ascontiguousarray(poly)), torch.from_numpy(history),
               torch.tensor(bool(has))]
        if self.with_dense:
            idx = i + np.arange(self.n_rows)
            out += [torch.from_numpy(np.ascontiguousarray(action[np.minimum(idx, e1 - 1)])),
                    torch.from_numpy(idx < e1)]
        return tuple(out)
