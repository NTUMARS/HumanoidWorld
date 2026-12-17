"""Explicit SIMPLE replay identities and lossless, checksummed episode inputs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

SIMPLE_COMMIT = '7089306435d75368a113ca713c0c4dacdc76529e'


@dataclass(frozen=True)
class TaskDefinition:
    uid: str
    module: str
    class_name: str
    controller: str
    robot_uid: str
    render_hz: int


def _definition(uid, class_name, controller='mp_amo', robot_uid='g1_wholebody', render_hz=50):
    return TaskDefinition(uid, 'simple.tasks.' + uid, class_name, controller, robot_uid, render_hz)


TASKS = MappingProxyType({
    'simple-newton/G1WholebodyBendPickMP-v0': _definition('g1_wholebody_bend_pick_mp', 'G1WholebodyBendPickMP'),
    'simple-newton/G1WholebodyBendPickAndPlaceOnSofaMP-v0': _definition('g1_wholebody_bend_pick_and_place_on_sofa_mp', 'G1WholebodyBendPickAndPlaceOnSofaMP'),
    'simple-newton/G1WholebodyLocomotionPickBetweenTablesMP-v0': _definition('g1_wholebody_locomotion_pick_between_tables_mp', 'G1WholebodyLocomotionPickBetweenTablesTaskMP'),
    'simple-newton/G1WholebodyOpenOvenTeleop-v0': _definition('g1_wholebody_open_oven_teleop', 'G1WholebodyOpenOvenTaskTeleop', 'sonic_decoupled', 'g1_sonic'),
    'simple-newton/G1WholebodyBendHandoverMP-v0': _definition('g1_wholebody_bend_handover_mp', 'G1WholebodyBendHandoverMP'),
})


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_environment_config(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError) as exc:
            raise ValueError('Malformed environment_config JSON') from exc
    if not isinstance(value, dict) or not isinstance(value.get('uid'), str):
        raise ValueError('environment_config must contain a task uid')
    state = value.get('dr_state_dict')
    if not isinstance(state, dict) or not isinstance(state.get('spatial'), dict) or not state['spatial']:
        raise ValueError('environment_config must contain recorded dr_state_dict.spatial poses')
    if not isinstance(state.get('scene'), dict) or not isinstance(state.get('target'), dict):
        raise ValueError('environment_config must contain recorded scene and target state')
    for name in ('container', 'articulated', 'distractors'):
        if state.get(name) is not None and not isinstance(state[name], dict):
            raise ValueError(f'Malformed recorded {name} state')
    if any(not isinstance(asset, dict) for asset in (state.get('distractors') or {}).values()):
        raise ValueError('Malformed recorded distractor state')
    required_poses = [str(state['target'].get('uid'))]
    for name, prefix in (('container', 'container_'), ('articulated', 'articulated_')):
        if state.get(name):
            required_poses.append(prefix + str(state[name].get('uid')))
    required_poses.extend(str(asset.get('uid')) for asset in (state.get('distractors') or {}).values())
    if any(key not in state['spatial'] for key in required_poses):
        raise ValueError('Recorded pose missing for target/container/articulated/distractor')
    for pose in state['spatial'].values():
        if not isinstance(pose, dict):
            raise ValueError('Malformed recorded pose')
        for field, width in (('position', 3), ('quaternion', 4)):
            vector = pose.get(field)
            if not isinstance(vector, list) or len(vector) != width or any(
                not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in vector
            ):
                raise ValueError(f'Malformed recorded pose {field}')
        if sum(x*x for x in pose['quaternion']) == 0:
            raise ValueError('Recorded pose quaternion cannot be zero')
    return value


@dataclass(frozen=True)
class EpisodeFixture:
    rows: Any  # Original pandas DataFrame; pandas is imported only when reading parquet.
    environment_config: dict
    manifest: dict


def validate_episode_rows(rows, *, episode: int, fps: float) -> None:
    """Validate recorded ordering and numbers without repairing or dropping rows."""
    import numpy as np
    if not rows:
        raise ValueError('Episode is empty')
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source fps')
    shapes = {}
    for index, row in enumerate(rows):
        for key, expected in (('episode_index', episode), ('frame_index', index)):
            value = row.get(key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value != expected:
                raise ValueError(f'Invalid {key} at row {index}')
        timestamp = row.get('timestamp')
        if (isinstance(timestamp, (bool, np.bool_))
                or not isinstance(timestamp, (int, float, np.integer, np.floating))
                or not math.isfinite(timestamp)
                or not math.isclose(timestamp, index/fps, rel_tol=1e-7, abs_tol=1e-6)):
            raise ValueError(f'Invalid timestamp at row {index}')
        for key in ('action', 'states'):
            if key == 'states' and key not in row:
                continue  # Original raw decoupled inputs have separate proprioception columns.
            values = np.asarray(row.get(key))
            if (values.ndim != 1 or values.size == 0 or values.dtype.kind not in 'iuf'
                    or not np.isfinite(values).all()):
                raise ValueError(f'Invalid finite numeric {key} vector at row {index}')
            if key in shapes and shapes[key] != values.shape:
                raise ValueError(f'Inconsistent {key} shape at row {index}')
            shapes[key] = values.shape


def load_episode(dataset_root: Path, episode: int, *, expected_hashes: dict[str, str] | None = None) -> EpisodeFixture:
    """Read exactly one LeRobot v2 parquet episode, without reindexing/filtering rows.

    expected_hashes maps dataset-relative paths to SHA-256. The checked-in fixture
    lock is automatically used for the materialized dataset/episode identities.
    Callers may additionally supply an independently trusted lock.
    """
    root = Path(dataset_root).resolve()
    if isinstance(episode, bool) or not isinstance(episode, int) or episode < 0:
        raise ValueError('episode must be a nonnegative integer')
    expected = dict(expected_hashes or {})
    lock_path = Path(__file__).resolve().parents[3] / 'versions/n5-fixtures.json'
    if lock_path.exists():
        for item in json.loads(lock_path.read_text()).get('fixtures', []):
            if root.as_posix().endswith('/' + item['dataset_suffix']) and episode == item['episode']:
                for path, digest in item['sha256'].items():
                    if path in expected and expected[path] != digest:
                        raise ValueError(f'Conflicting SHA-256 lock: {path}')
                    expected[path] = digest
    for relative, digest in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Fixture path escapes dataset root')
        if sha256(path) != digest:
            raise ValueError(f'SHA-256 mismatch: {path}')
    info_path, episodes_path = root / 'meta/info.json', root / 'meta/episodes.jsonl'
    info = json.loads(info_path.read_text())
    matches = [item for line in episodes_path.read_text().splitlines() if line.strip()
               for item in [json.loads(line)] if item.get('episode_index') == episode]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one metadata record for episode {episode}, found {len(matches)}')
    record = matches[0]
    config = validate_environment_config(record.get('environment_config'))
    fps = info.get('fps')
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not 0 < fps < float('inf'):
        raise ValueError('Invalid source fps')
    chunk_size = info.get('chunks_size', 1000)
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('Invalid chunks_size')
    relative = info['data_path'].format(episode_chunk=episode // chunk_size, episode_index=episode)
    parquet = (root / relative).resolve()
    if not parquet.is_relative_to(root):
        raise ValueError('Episode path escapes dataset root')
    digest = sha256(parquet)
    import pandas as pd
    rows = pd.read_parquet(parquet)
    if len(rows) != record.get('length'):
        raise ValueError(f'Episode {episode} length mismatch: metadata {record.get("length")}, rows {len(rows)}')
    if 'episode_index' not in rows or not (rows['episode_index'] == episode).all():
        raise ValueError('Parquet contains mismatched episode indices')
    validate_episode_rows(rows.to_dict('records'), episode=episode, fps=fps)
    manifest = {'dataset_root': str(root), 'episode': episode, 'length': len(rows), 'fps': fps,
                'format': 'lerobot', 'codebase_version': info.get('codebase_version'),
                'sha256': {'meta/info.json': sha256(info_path), 'meta/episodes.jsonl': sha256(episodes_path), relative: digest},
                'environment_config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
    return EpisodeFixture(rows, config, manifest)
