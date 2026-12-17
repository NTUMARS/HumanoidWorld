"""Per-episode evidence of one collection attempt, written at the TaskEnv's frame ticks (``frame_fps``: 30 Hz by default,
50 Hz with a profile's ``frame_fps: 50``); metadata.json records a rate other than 30).

An ``EpisodeRecorder`` subscribes to ``TaskEnv.on_frame`` for one episode and writes into the episode directory:

- ``frames.jsonl``: every ``frame_state()`` field except ``body_q``, one JSON object per frame. Floats are written
  with ``repr`` precision, so the values read back are the recorded ones (the LeRobot export relies on it).
- ``states.jsonl``: ``frame_index``, ``sim_time`` (s), ``physics_step``, ``stage`` and ``body_q`` (N x 7: x y z qx qy
  qz qw, Newton body order, rounded to 1e-6) per frame: the rows the offline renderers and audits read
  (``evaluation/runners/eai_route_walk_render.py``, ``eai_fridge_open_render.py``, ``eai_prop_clearance.py``).
- ``metadata.json``: ``env.scene.metadata()`` (``body_labels``, ``scene``, ``task_layout``, ``robot_mjcf``), which those
  readers take beside ``states.jsonl``.
- Supplemental JSON artifacts emitted through ``TaskEnv.on_artifact`` (e.g. native-rate expert contact traces).
- ``garment_states.npz``: only for a scene with garments (engine/home_soft/garment.py): every particle's position at
  every frame, for the offline renderer (rendering/garment_display.py).
- ``result.json``: the attempt's outcome (``finish``): success, per-predicate results, score, stop reason or
  ExpertFailure, seed, levels, notices, wall times and the recorder's own frame summary.

The recorder never advances or changes the simulation; it only serializes what the environment hands it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

FRAMES_FILE = 'frames.jsonl'
STATES_FILE = 'states.jsonl'
METADATA_FILE = 'metadata.json'
RESULT_FILE = 'result.json'
BODY_Q_DECIMALS = 6  # 1 um / 1e-6 quaternion: render and clearance inputs, not used for export or QA


def to_jsonable(value: Any) -> Any:
    """``json.dumps(default=...)`` hook for numpy values, paths, sets and bytes."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if isinstance(value, (bytes, bytearray)):
        return value.decode('utf-8', 'replace')
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def dumps_line(value: Any) -> str:
    return json.dumps(value, default=to_jsonable, separators=(',', ':'))


def write_json(path: Path, value: Any) -> None:
    """Write through a temporary file so a reader never sees a half-written JSON file."""
    path = Path(path)
    tmp = path.with_name(f'{path.name}.tmp-{os.getpid()}')  # per process: shards rewrite summary.json concurrently
    tmp.write_text(json.dumps(value, default=to_jsonable, indent=1) + '\n')
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


class EpisodeRecorder:
    """Records one episode of a ``TaskEnv`` (pinned contract: ``on_frame`` callbacks with ``frame_state()``)."""

    def __init__(self, episode_dir: Path, *, task_id: str, config_name: str, seed: int, levels=()):
        self.episode_dir = Path(episode_dir)
        self.task_id = task_id
        self.config_name = config_name
        self.seed = int(seed)
        self.levels = list(levels)
        self.frames = 0
        self.first_frame: dict | None = None
        self.last_frame: dict | None = None
        self.stages: list[str] = []
        self.notices: list[str] = []
        self.g1_debug_frames = 0
        self.frame_gaps = 0
        self.body_count: int | None = None
        self._env = None
        self._frames_file = None
        self._states_file = None
        self._garments = None

    # -- lifecycle -------------------------------------------------------------------------------------------------
    def begin(self, env, *, scene_appearance=None) -> None:
        """Create the episode directory, write metadata.json and subscribe to ``env.on_frame``."""
        self.episode_dir.mkdir(parents=True, exist_ok=False)
        from humanoid_newton.rendering.scene_appearance import appearance_metadata
        metadata = env.scene.metadata()
        if int(getattr(env, 'frame_fps', 30)) != 30:  # frames.jsonl rate; absent = 30 Hz (every older episode)
            metadata = dict(metadata, frame_fps=int(env.frame_fps))
        write_json(self.episode_dir / METADATA_FILE, appearance_metadata(metadata, scene_appearance))
        self._frames_file = (self.episode_dir / FRAMES_FILE).open('w')
        self._states_file = (self.episode_dir / STATES_FILE).open('w')
        if getattr(env.scene, 'garments', None) is not None:
            from humanoid_newton.rendering.garment_display import GarmentFrames
            self._garments = GarmentFrames(env.scene)
        env.on_frame.append(self.on_frame)
        if hasattr(env, 'on_artifact'):
            env.on_artifact.append(self.on_artifact)
        self._env = env

    def detach(self) -> None:
        """Unsubscribe and close the frame files (idempotent)."""
        if self._env is not None:
            callbacks = self._env.on_frame
            while self.on_frame in callbacks:
                callbacks.remove(self.on_frame)
            artifacts = getattr(self._env,'on_artifact',[])
            while self.on_artifact in artifacts:
                artifacts.remove(self.on_artifact)
            self._env = None
        for name in ('_frames_file', '_states_file'):
            handle = getattr(self, name)
            if handle is not None:
                handle.close()
                setattr(self, name, None)
        if self._garments is not None:
            self._garments.write(self.episode_dir)
            self._garments = None

    def on_artifact(self, name: str, value: Any) -> None:
        """Persist additional task evidence with this episode, never in another seed's log."""
        if self._env is None:
            raise RuntimeError('EpisodeRecorder.on_artifact called outside begin()/detach()')
        path = Path(name)
        if (path.name!=name or path.suffix!='.json' or
                name in (FRAMES_FILE,STATES_FILE,METADATA_FILE,RESULT_FILE)):
            raise ValueError(f'Expected a supplemental JSON artifact filename, got {name!r}')
        write_json(self.episode_dir/path,value)

    # -- per frame -------------------------------------------------------------------------------------------------
    def on_frame(self, state: dict) -> None:
        if self._frames_file is None:
            raise RuntimeError('EpisodeRecorder.on_frame called outside begin()/detach()')
        body_q = state.get('body_q')
        if body_q is None:
            raise ValueError(f'frame {state.get("frame_index")} carries no body_q (renderer input)')
        body_q = np.asarray(body_q, dtype=float)
        if body_q.ndim != 2 or body_q.shape[1] != 7:
            raise ValueError(f'body_q must be N x 7 (x y z qx qy qz qw), got {body_q.shape}')
        if self.body_count is None:
            self.body_count = len(body_q)
        elif len(body_q) != self.body_count:
            raise ValueError(f'body_q changed from {self.body_count} to {len(body_q)} bodies within an episode')
        frame = {key: value for key, value in state.items() if key != 'body_q'}
        self._frames_file.write(dumps_line(frame) + '\n')
        row = {'frame_index': state.get('frame_index'), 'sim_time': state.get('sim_time_s'),
               'physics_step': state.get('physics_step'), 'stage': state.get('stage'),
               'body_q': np.round(body_q, BODY_Q_DECIMALS).tolist()}
        self._states_file.write(dumps_line(row) + '\n')
        if self._garments is not None:
            self._garments.add(state.get('frame_index'))

        summary = {key: state.get(key) for key in ('frame_index', 'sim_time_s', 'physics_step', 'stage')}
        if self.last_frame is not None and summary['frame_index'] != self.last_frame['frame_index'] + 1:
            self.frame_gaps += 1
            if self.frame_gaps == 1:
                self.notices.append(f'frame_index jumps from {self.last_frame["frame_index"]} to '
                                    f'{summary["frame_index"]} (frames must be contiguous for export)')
        if self.first_frame is None:
            self.first_frame = summary
        self.last_frame = summary
        self.frames += 1
        if state.get('g1_debug') is not None:
            self.g1_debug_frames += 1
        stage = state.get('stage')
        if stage is not None and stage not in self.stages:
            self.stages.append(stage)

    # -- outcome ---------------------------------------------------------------------------------------------------
    def frame_summary(self) -> dict:
        first, last = self.first_frame or {}, self.last_frame or {}
        duration = None
        if first.get('sim_time_s') is not None and last.get('sim_time_s') is not None:
            duration = float(last['sim_time_s']) - float(first['sim_time_s'])
        return {'frames': self.frames, 'first_frame': first or None, 'last_frame': last or None,
                'sim_duration_s': duration, 'g1_debug_frames': self.g1_debug_frames, 'frame_gaps': self.frame_gaps,
                'bodies': self.body_count, 'stages': list(self.stages)}

    def finish(self, outcome: dict) -> dict:
        """Detach, then write result.json: the caller's outcome plus identity and the frame summary."""
        self.detach()
        result = {'task': self.task_id, 'config': self.config_name, 'seed': self.seed, 'levels': self.levels}
        result.update(outcome)
        result['recording'] = self.frame_summary()
        result['notices'] = list(outcome.get('notices', [])) + self.notices
        wall = outcome.get('wall_s') or {}
        duration = result['recording']['sim_duration_s']
        if duration is not None and wall.get('expert', 0) > 0:
            result['realtime_factor'] = duration / wall['expert']  # simulated seconds per wall second of the expert
        write_json(self.episode_dir / RESULT_FILE, result)
        return result
