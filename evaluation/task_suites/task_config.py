"""A3/A7 task configurations: one shared initial scene on the Hub, then each task's own settings.

Two layers, as the project's task-config interface (``configs/tasks/<task>.yaml``):

1. The shared initial scene, ``configs/tasks/eai_kitchen_initial_scene.yaml``: the EAI kitchen as recorded in a
   published start archive (pinned dataset revision): room scan and background, lighting, the refrigerator,
   cabinets and glass doors. A3 and A7 use the same one.
2. The task configuration, ``configs/tasks/a3.yaml`` / ``a7.yaml``: what the task changes on top of it.
   - ``scene_id``: the task's scene name.
   - ``layout.robot_start``: the robot's nominal base pose; the cases' offsets act around it.
   - ``layout.fixed_objects``: per-object overrides by name (any field: pose, asset, door adapter, joint behaviours,
     initial joint angles); ``remove: true`` drops one, a new name adds one.
   - ``initial_state``: the task's recorded start (physics settings, SONIC neutral row, door flow; the robot's recorded
     pose). A3: the same published archive; A7: its reference directory in this repository.

The evaluation builds every case's scene as shared scene + task overrides, so editing a copy of the task YAML
(``--task-config``) edits every case, and the generalization conditions act on top. The case receipts and the
evaluation protocol record ``sha256`` (the scene fields and the pinned shared scene); run_suite refuses A3 cases
compiled from another configuration.

``HB_INITIAL_SCENE_ARCHIVE`` may name a local copy of the shared scene's archive (hosts without Hub access).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tarfile

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIGS = {'A3': REPO / 'configs/tasks/a3.yaml', 'A7': REPO / 'configs/tasks/a7.yaml'}
SCENE_KEYS = ('id', 'scene_id', 'initial_scene', 'initial_state', 'layout')
TASK_SCENE_FIELDS = ('robot_initial_pose',)  # kept from the task's own recording, not the shared scene


def config_path(task: str, path: Path | None = None) -> Path:
    return Path(path) if path is not None else DEFAULT_CONFIGS[task.upper()]


def load(task: str, path: Path | None = None) -> dict:
    source = config_path(task, path)
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if str(config.get('id', '')).upper() != task.upper():
        raise ValueError(f'{source} is not a {task} task configuration')
    shared = REPO / config['initial_scene']
    config['initial_scene'] = dict(yaml.safe_load(shared.read_text(encoding='utf-8')), file=config['initial_scene'])
    return config


def _as_hashed(value):
    """A pinned dataset entry as the published case receipts hashed it: its dataset named with the organization of the
    benchmark's repositories (the configuration names it without)."""
    if isinstance(value, dict) and isinstance(value.get('dataset'), str) and '/' not in value['dataset']:
        from evaluation.hb_eval.hub import ORGANIZATION
        return dict(value, dataset=f"{ORGANIZATION}/{value['dataset']}")
    return value


def sha256(task: str, path: Path | None = None) -> str:
    """SHA-256 of what decides the cases (scene fields and the pinned shared scene), not of comments or downloads."""
    config = load(task, path)
    scene = {key: _as_hashed(config.get(key)) for key in SCENE_KEYS}
    return hashlib.sha256(json.dumps(scene, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _published(entry: dict, local: str | None = None, cache_dir: Path | None = None) -> Path:
    if local:
        path = Path(local)
    elif os.environ.get('HB_OFFLINE') == '1':
        # Both kitchen tasks pin the same archive. Do not consult a machine's Hub cache.
        path = REPO / 'assets/hf/datasets' / entry['dataset'] / entry['revision'] / entry['path']
        if not path.is_file():
            path = REPO / 'cache/initial_scene.tar.gz'  # Legacy bundles.
    else:
        from evaluation.hb_eval.hub import hf_hub_download

        path = Path(hf_hub_download(entry['dataset'], entry['path'], repo_type='dataset', revision=entry['revision'],
                                    cache_dir=cache_dir))
    if not path.is_file():
        raise FileNotFoundError(f'{path} ({entry["dataset"]}@{entry["revision"]}/{entry["path"]})')
    return path


def initial_scene(config: dict, cache_dir: Path | None = None) -> dict:
    """The shared initial scene (a dict in the recorded ``actual_initial_scene`` format)."""
    entry = config['initial_scene']
    path = _published(entry, os.environ.get('HB_INITIAL_SCENE_ARCHIVE'), cache_dir)
    with tarfile.open(path, 'r:gz') as archive:
        execution = json.load(archive.extractfile(entry['member']))
    return execution['actual_initial_scene']


def initial_state(config: dict, cache_dir: Path | None = None) -> Path:
    """The task's recorded start: a local path, downloaded (pinned) when it comes from a dataset."""
    state = config['initial_state']
    if 'repository_path' in state:
        return REPO / state['repository_path']
    shared = config['initial_scene']
    local = os.environ.get('HB_INITIAL_SCENE_ARCHIVE') if all(
        state.get(k) == shared.get(k) for k in ('dataset', 'revision', 'path')) else None
    return _published(state, local, cache_dir)


def build_scene(config: dict, recorded: dict, shared: dict | None = None) -> dict:
    """Shared initial scene + the task's overrides; ``recorded`` is the task recording's own scene."""
    scene = copy.deepcopy(shared if shared is not None else initial_scene(config))
    for field in TASK_SCENE_FIELDS:
        scene[field] = copy.deepcopy(recorded[field])
    scene['id'] = config['scene_id']
    objects = {item['name']: item for item in scene['fixed_objects']}
    order = [item['name'] for item in scene['fixed_objects']]
    for entry in config['layout'].get('fixed_objects', []):
        name = entry['name']
        if entry.get('remove'):
            objects.pop(name, None)
            continue
        if name not in objects:
            objects[name] = {'name': name, 'loader': 'articulated_usd'}
            order.append(name)
        objects[name].update(copy.deepcopy({k: v for k, v in entry.items() if k != 'name'}))
        missing = [k for k in ('asset_id', 'position_m', 'rotation_deg') if k not in objects[name]]
        if missing:
            raise ValueError(f'layout.fixed_objects {name}: missing {", ".join(missing)}')
    scene['fixed_objects'] = [objects[name] for name in order if name in objects]
    return scene


def apply_layout(execution: dict, config: dict, shared: dict | None = None) -> dict:
    """Replace a recorded execution's scene by the configured one and set the nominal robot start (returns a copy)."""
    execution = copy.deepcopy(execution)
    execution['actual_initial_scene'] = build_scene(config, execution['actual_initial_scene'], shared)
    start = config['layout']['robot_start']
    pose = [*start['position_m'], *start['rotation_deg']]
    if len(pose) != 6:
        raise ValueError('layout.robot_start needs position_m (x, y, z) and rotation_deg (roll, pitch, yaw)')
    execution['collection_randomization']['nominal_world_pose'] = [float(v) for v in pose]
    return execution
