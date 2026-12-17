"""LeRobot v2.1 export of a collection run, in the schema of the real G1 + official INSPIRE datasets.

    from humanoid_newton.collect.lerobot_export import export_run
    export_run('data/walk_to_target/demo_clean')     # -> data/walk_to_target/demo_clean/lerobot/
    # bash scripts/hb.sh export walk_to_target demo_clean

Input: the accepted episodes of a run (``seed.txt``, exported in ascending seed order) with their ``frames.jsonl``,
``result.json``, ``qa.json`` and offline renders ``ego_view.mp4`` and ``chest.mp4`` (``hb render``). Output, as
GR00T's ``run_data_exporter.py`` + LeRobot (git a445d9c9, CODEBASE_VERSION v2.1) write it, with the 41 features of
``configs/collect/lerobot_g1_inspire_v21.json`` (copied from the real ``meta/info.json``, except the INSPIRE hand slots of
``observation.state`` and ``action.wbc``):

    data/chunk-000/episode_000000.parquet      39 columns (41 features minus the 2 videos); HF ``huggingface`` schema
                                               metadata, fixed-size lists, 1000-row groups, snappy
    videos/chunk-000/observation.images.{ego_view,chest}/episode_000000.mp4   h264 yuv420p 640x480 30 fps
    (a profile with frame_fps 50: 50 Hz rows and videos, each row the latest 30 fps camera image, as the official
    SONIC exporter; info.json fps 50)
    meta/info.json  tasks.jsonl  episodes.jsonl  episodes_stats.jsonl (LeRobot compute_episode_stats, no video
                    stats, as the real exporter)  modality.json (real, with the state slices of this layout)
    sim/chunk-000/episode_000000.parquet       sim-only sidecar; never part of ``features``
    meta/sim_episodes.jsonl                    seed, task, configs, provenance, cameras, randomization, checker

Sim -> real feature mapping (frame k = the k-th frame tick at the recording rate, 30 Hz by default; 50 Hz with a profile's
frame_fps 50; timestamp = k / rate):

    observation.state            41: g1_debug body_q (29, MuJoCo order) placed by joint name, then the measured left
                                 and right INSPIRE opening (inspire_state, 6 each, as observation.inspire_*_hand_state).
                                 With observation.projected_gravity it is the policies' state44. The real datasets
                                 instead hold 43 columns with 14 zero Dex3 slots after each arm
    action.wbc                   41: g1_debug last_action by name, then the left and right INSPIRE command
                                 (inspire_cmd, as teleop.inspire_*_hand_cmd)
    observation.eef_state        FK of the GR00T URDF (g1_29dof_with_hand.urdf) from observation.state, joints
                                 clipped to the RobotModel limits +-1e-6 as Pinocchio's cache_forward_kinematics does:
                                 wrist_yaw_link position + quaternion (wxyz, scipy) in the pelvis frame
    observation.root_orientation g1_debug base_quat (wxyz); identity when absent (real exporter rule)
    observation.projected_gravity  R(base_quat)^-1 (0, 0, -1), float32-rounded as compute_projected_gravity
    observation.cpp_rotation_offset  g1_debug init_ref_data_root_rot_array, else identity
    observation.init_base_quat   g1_debug init_base_quat, else identity
    action.motion_token          g1_debug token_state (64), zeros when absent (real exporter rule)
    teleop.delta_heading         g1_debug delta_heading, else 0
    observation.root_position    constant (0, -1, 0.793) as in the real data (SONIC's fixed base_trans_measured);
                                 a differing g1_debug value is reported as a notice
    observation.inspire_{left,right}_hand_state  frame inspire_state (sim rt/inspire/state: pinky, ring, middle,
                                 index, thumb_bend, thumb_rotation; 0..1, 1 = open), float32
    teleop.inspire_{left,right}_hand_cmd  frame inspire_cmd (sim rt/inspire/cmd), float32; ones when absent
    teleop.inspire_hand_cmd_age_ms  frame inspire_cmd_age_ms when the env provides it, else 0 (lockstep: the command
                                 is current at the tick); -1 without a command (real rule)
    other teleop.*               the real exporter's values without a PICO pose stream or planner message
                                 (stream_mode 0): zeros, identity quaternion / rot6d, planner speed/height -1, ...

H2 + Sharpa (``--schema configs/collect/lerobot_h2_sharpa_v21.json``, ``robot: h2_sharpa``): each frame carries
``h2`` = {body_q, body_target: 31 in ``state_layout.body_actuated_joints`` order; base_quat: wxyz; hand_q,
hand_target: {left, right}: 22 in the Sharpa order of ``state_layout``; tactile (optional): {left, right}: 15, the
fx, fy, fz of the thumb, index, middle, ring and pinky fingertips}:

    observation.state            75: h2 body_q, then hand_q left and right (rad)
    action.wbc                   75: h2 body_target (SONIC LowCmd position targets), then hand_target left and right
    observation.eef_state        FK of the H2 URDF chains in the schema from observation.state (as for G1)
    observation.root_orientation, observation.projected_gravity   h2 base_quat, as for G1
    observation.tactile_{left,right}_hand  h2 tactile, float32; zeros with a notice where the frame has none

PyArrow and PyAV are imported lazily and installed in the project simulation environment by ``install.sh``.
The CLI retains ``HB_EXPORT_PYTHON`` as a compatibility fallback for older environments.
This module never imports newton or warp.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime
from fractions import Fraction
import json
import hashlib
from pathlib import Path
import shutil

import numpy as np

from .loop import EPISODES_DIR, REPO_ROOT, read_seeds
from .qa import QA_FILE
from .recorder import FRAMES_FILE, RESULT_FILE, read_jsonl, to_jsonable

SCHEMA_PATH = REPO_ROOT / 'configs' / 'collect' / 'lerobot_g1_inspire_v21.json'
EXPORT_DIR = 'lerobot'
SIM_PATH = 'sim/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
IDENTITY_WXYZ = (1.0, 0.0, 0.0, 0.0)
DEFAULT_FEATURE_KEYS = ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')


class ExportError(RuntimeError):
    """The run cannot be exported as it is; the message says what to do."""


class MissingVideosError(ExportError):
    """Accepted episodes lack their offline renders (``hb render``)."""


def load_schema(path=None) -> dict:
    return json.loads(Path(path or SCHEMA_PATH).read_text())


# -- kinematics and orientation (GR00T exporter semantics) -------------------------------------------------------------
def _rpy_matrix(rpy) -> np.ndarray:
    """URDF origin rotation: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_rotations(axis, angles) -> np.ndarray:
    """(n, 3, 3) rotations about a fixed unit axis (Rodrigues)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3)[None] + s * k[None] + (1 - c) * (k @ k)[None]


class EefFk:
    """``observation.eef_state`` of GR00T's exporter: fixed-base FK of the wrist_yaw_link frames in the pelvis frame.

    ``schema['eef_fk']`` holds the URDF joint origins/axes along pelvis -> {left,right}_wrist_yaw_link and the
    RobotModel joint limits (supplemental info) that ``cache_forward_kinematics`` clips to (margin 1e-6).
    """

    def __init__(self, fk: dict, joint_names: list[str]):
        index = {name: i for i, name in enumerate(joint_names)}
        self.margin = float(fk['clip_margin'])
        self.chains = {side: [(index[j['joint']], np.asarray(j['xyz'], float), _rpy_matrix(j['rpy']),
                               np.asarray(j['axis'], float), float(j['limit'][0]), float(j['limit'][1]))
                              for j in fk['chains'][side]] for side in ('left', 'right')}

    def __call__(self, q: np.ndarray) -> np.ndarray:
        from scipy.spatial.transform import Rotation
        q = np.atleast_2d(np.asarray(q, float))
        parts = []
        for side in ('left', 'right'):
            rot = np.repeat(np.eye(3)[None], len(q), axis=0)
            pos = np.zeros((len(q), 3))
            for column, xyz, r_origin, axis, low, high in self.chains[side]:
                angle = np.clip(q[:, column], low + self.margin, high - self.margin)
                pos = pos + rot @ xyz
                rot = rot @ r_origin @ _axis_rotations(axis, angle)
            quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
            parts.append(np.concatenate([pos, quat], axis=1))
        return np.concatenate(parts, axis=1)


def projected_gravity(base_quat_wxyz) -> np.ndarray:
    """``compute_projected_gravity`` of the real exporter: R^-1 (0, 0, -1), float32, stored as float64."""
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_quat(np.asarray(base_quat_wxyz, dtype=np.float64), scalar_first=True)
    return rotation.inv().apply(np.array([0.0, 0.0, -1.0])).astype(np.float32).astype(np.float64)


def extract_root_position(g1_debug: dict, keys) -> np.ndarray | None:
    """The real exporter's root-position search over a g1_debug message (first key with >= 3 values)."""
    for key in keys:
        if key in g1_debug:
            value = np.asarray(g1_debug[key], dtype=np.float64).reshape(-1)
            if value.size >= 3:
                return value[:3]
    return None


# -- frames -> columns -------------------------------------------------------------------------------------------------
def _vector(message: dict, key: str, size: int, frame_index) -> np.ndarray:
    value = np.asarray(message.get(key, ()), dtype=np.float64).reshape(-1)
    if value.size != size:
        raise ExportError(f'frame {frame_index}: {key} has {value.size} values, expected {size}')
    return value


H2_KEYS = ('body_q', 'body_target', 'base_quat', 'hand_q', 'hand_target')


def _complete(frame: dict, robot: str = 'g1_inspire') -> bool:
    if robot == 'h2_sharpa':
        h2 = frame.get('h2')
        return (isinstance(h2, dict) and all(key in h2 for key in H2_KEYS)
                and all(h2[key].get(side) is not None for key in ('hand_q', 'hand_target') for side in ('left', 'right')))
    debug, hands = frame.get('g1_debug'), frame.get('inspire_state')
    return (isinstance(debug, dict) and 'body_q' in debug and 'last_action' in debug
            and isinstance(hands, dict) and hands.get('left') is not None and hands.get('right') is not None)


def first_complete_frame(frames: list[dict], robot: str = 'g1_inspire') -> int:
    """Leading frames before SONIC's first g1_debug or the first INSPIRE state (H2: the first complete ``h2``
    record) are not exported (the real exporter does not record before both streams exist); a frame missing them
    later is an error."""
    what = f'h2 ({", ".join(H2_KEYS)})' if robot == 'h2_sharpa' else 'g1_debug (body_q, last_action) and inspire_state'
    start = next((i for i, frame in enumerate(frames) if _complete(frame, robot)), None)
    if start is None:
        raise ExportError(f'no frame carries {what}')
    late = [frames[i].get('frame_index') for i in range(start, len(frames)) if not _complete(frames[i], robot)]
    if late:
        raise ExportError(f'{what} missing on frames {late[:5]} after recording started')
    return start


def build_episode(frames: list[dict], schema: dict, fk: EefFk, *, episode_index: int, index_offset: int,
                  task_index: int) -> tuple[dict, list[str]]:
    """Feature arrays of one episode (complete frames only) with the real exporter's dtypes, plus notices.

    Arrays are shaped as the real exporter's episode buffer before ``compute_episode_stats``: (n, d) for frame
    features (d = 1 for scalars) and (n,) for timestamp, frame_index, episode_index, index and task_index.
    """
    if schema.get('robot') == 'h2_sharpa':
        return build_h2_episode(frames, schema, fk, episode_index=episode_index, index_offset=index_offset,
                                task_index=task_index)
    features, fill, layout = schema['features'], schema['sim_fill'], schema['state_layout']
    names = features['observation.state']['names']
    position = {name: i for i, name in enumerate(names)}
    body = [position[name] for name in layout['body_actuated_joints']]
    hands = {side: [position[name] for name in layout[f'{side}_hand']] for side in ('left', 'right')}
    fps, n = schema['fps'], len(frames)
    notices = Counter()
    state, action = np.zeros((n, len(names))), np.zeros((n, len(names)))
    orientation, gravity = np.empty((n, 4)), np.empty((n, 3))
    offset, init_quat = np.empty((n, 4)), np.empty((n, 4))
    heading, token = np.empty((n, 1)), np.empty((n, 64))
    hand_state = {side: np.empty((n, 6), np.float32) for side in ('left', 'right')}
    hand_cmd = {side: np.empty((n, 6), np.float32) for side in ('left', 'right')}
    cmd_age = np.empty((n, 1), np.float32)
    root_default = np.asarray(fill['root_position'], np.float64)
    for k, frame in enumerate(frames):
        debug, label = frame['g1_debug'], frame.get('frame_index', k)
        state[k, body] = _vector(debug, 'body_q', len(body), label)
        action[k, body] = _vector(debug, 'last_action', len(body), label)
        if 'base_quat' in debug:
            quat = _vector(debug, 'base_quat', 4, label)
            orientation[k], gravity[k] = quat, projected_gravity(quat)
            offset[k] = (_vector(debug, 'init_ref_data_root_rot_array', 4, label)
                         if 'init_ref_data_root_rot_array' in debug else IDENTITY_WXYZ)
        else:
            orientation[k], gravity[k], offset[k] = IDENTITY_WXYZ, (0.0, 0.0, -1.0), IDENTITY_WXYZ
            notices['g1_debug base_quat absent: identity orientation'] += 1
        init_quat[k] = _vector(debug, 'init_base_quat', 4, label) if 'init_base_quat' in debug else IDENTITY_WXYZ
        heading[k, 0] = float(np.asarray(debug.get('delta_heading', 0.0), dtype=np.float64).reshape(-1)[0])
        if 'token_state' in debug:
            token[k] = _vector(debug, 'token_state', 64, label)
        else:
            token[k] = 0.0
            notices['g1_debug token_state absent: motion token 0'] += 1
        root = extract_root_position(debug, fill['root_position_keys'])
        if root is not None and not np.allclose(root, root_default, atol=1e-9):
            notices[f'g1_debug root position {np.round(root, 4).tolist()} differs from the constant '
                    f'{root_default.tolist()} written'] += 1
        for side in ('left', 'right'):
            hand_state[side][k] = np.asarray(frame['inspire_state'][side], dtype=np.float32)
        command = frame.get('inspire_cmd') or {}
        if command.get('left') is not None and command.get('right') is not None:
            for side in ('left', 'right'):
                hand_cmd[side][k] = np.asarray(command[side], dtype=np.float32)
            cmd_age[k, 0] = frame.get('inspire_cmd_age_ms', fill['inspire_cmd_age_ms_lockstep'])
        else:
            for side in ('left', 'right'):
                hand_cmd[side][k] = fill['inspire_cmd_missing']
            cmd_age[k, 0] = fill['inspire_cmd_age_ms_missing']
            notices['inspire_cmd absent: command 1 (open), age -1'] += 1
        for side in ('left', 'right'):
            state[k, hands[side]], action[k, hands[side]] = hand_state[side][k], hand_cmd[side][k]
    arrays = {
        'observation.state': state,
        'observation.eef_state': fk(state),
        'action.wbc': action,
        'observation.root_orientation': orientation,
        'observation.projected_gravity': gravity,
        'observation.cpp_rotation_offset': offset,
        'observation.init_base_quat': init_quat,
        'teleop.delta_heading': heading,
        'action.motion_token': token,
        'teleop.inspire_left_hand_cmd': hand_cmd['left'],
        'teleop.inspire_right_hand_cmd': hand_cmd['right'],
        'teleop.inspire_hand_cmd_age_ms': cmd_age,
        'observation.root_position': np.repeat(root_default[None], n, axis=0),
        'observation.inspire_left_hand_state': hand_state['left'],
        'observation.inspire_right_hand_state': hand_state['right'],
        'timestamp': np.array([i / fps for i in range(n)]),
        'frame_index': np.arange(n, dtype=np.int64),
        'episode_index': np.full((n,), episode_index, dtype=np.int64),
        'index': np.arange(index_offset, index_offset + n, dtype=np.int64),
        'task_index': np.full((n,), task_index, dtype=np.int64),
    }
    for key, value in fill['teleop_defaults'].items():
        arrays[key] = np.repeat(np.asarray(value, dtype=features[key]['dtype'])[None], n, axis=0)
    return _columns(arrays, features, n), [f'{text} ({count} frames)' for text, count in notices.items()]


def build_h2_episode(frames: list[dict], schema: dict, fk: EefFk, *, episode_index: int, index_offset: int,
                     task_index: int) -> tuple[dict, list[str]]:
    """build_episode for H2 + Sharpa frames (the ``h2`` record of the module docstring)."""
    features, fill, layout = schema['features'], schema['sim_fill'], schema['state_layout']
    n, notices = len(frames), Counter()
    widths = (len(layout['body_actuated_joints']), len(layout['left_hand']), len(layout['right_hand']))
    state, action = np.empty((n, sum(widths))), np.empty((n, sum(widths)))
    orientation, gravity = np.empty((n, 4)), np.empty((n, 3))
    tactile = {side: np.empty((n, len(fill['tactile_missing'])), np.float32) for side in ('left', 'right')}
    for k, frame in enumerate(frames):
        h2, label = frame['h2'], frame.get('frame_index', k)
        for out, body_key, hand_key in ((state, 'body_q', 'hand_q'), (action, 'body_target', 'hand_target')):
            out[k] = np.r_[_vector(h2, body_key, widths[0], label), _vector(h2[hand_key], 'left', widths[1], label),
                           _vector(h2[hand_key], 'right', widths[2], label)]
        orientation[k] = _vector(h2, 'base_quat', 4, label)
        gravity[k] = projected_gravity(orientation[k])
        touch = h2.get('tactile') or {}
        for side in ('left', 'right'):
            if touch.get(side) is not None:
                tactile[side][k] = _vector(touch, side, tactile[side].shape[1], label)
            else:
                tactile[side][k] = fill['tactile_missing']
                notices[f'h2 tactile {side} absent: zeros'] += 1
    arrays = {
        'observation.state': state,
        'observation.eef_state': fk(state),
        'action.wbc': action,
        'observation.root_orientation': orientation,
        'observation.projected_gravity': gravity,
        'observation.tactile_left_hand': tactile['left'],
        'observation.tactile_right_hand': tactile['right'],
        'timestamp': np.array([i / schema['fps'] for i in range(n)]),
        'frame_index': np.arange(n, dtype=np.int64),
        'episode_index': np.full((n,), episode_index, dtype=np.int64),
        'index': np.arange(index_offset, index_offset + n, dtype=np.int64),
        'task_index': np.full((n,), task_index, dtype=np.int64),
    }
    return _columns(arrays, features, n), [f'{text} ({count} frames)' for text, count in notices.items()]


def _columns(arrays: dict, features: dict, n: int) -> dict:
    """The episode's feature arrays in schema order, dtype and shape (videos excluded)."""
    columns = {}
    for key, feature in features.items():
        if feature['dtype'] == 'video':
            continue
        if key not in arrays:
            raise ExportError(f'no sim source for feature {key}')
        array = np.asarray(arrays[key])
        if key not in DEFAULT_FEATURE_KEYS:
            array = array.astype(feature['dtype'], copy=False)
            if array.shape != (n, *feature['shape']):
                raise ExportError(f'{key}: built shape {array.shape}, schema {feature["shape"]}')
        columns[key] = array
    return columns


def episode_stats(columns: dict) -> dict:
    """LeRobot ``compute_episode_stats`` for non-video features (min, max, mean, std, count), JSON-ready."""
    stats = {}
    for key, array in columns.items():
        keepdims = array.ndim == 1
        stats[key] = {'min': np.min(array, axis=0, keepdims=keepdims).tolist(),
                      'max': np.max(array, axis=0, keepdims=keepdims).tolist(),
                      'mean': np.mean(array, axis=0, keepdims=keepdims).tolist(),
                      'std': np.std(array, axis=0, keepdims=keepdims).tolist(),
                      'count': [len(array)]}
    return stats


# -- parquet -----------------------------------------------------------------------------------------------------------
def _arrow_type(pa, dtype: str):
    return {'float64': pa.float64(), 'float32': pa.float32(), 'int64': pa.int64(), 'int32': pa.int32(),
            'bool': pa.bool_()}[dtype]


def huggingface_metadata(features: dict) -> str:
    """The ``huggingface`` schema metadata HF datasets writes for LeRobot's features (videos excluded)."""
    out = {}
    for key, feature in features.items():
        if feature['dtype'] == 'video':
            continue
        value = {'dtype': feature['dtype'], '_type': 'Value'}
        shape = list(feature['shape'])
        if shape == [1]:
            out[key] = value
        else:
            # Nested fixed-length sequences, innermost first (a [10, 24, 24] map is Sequence(Sequence(Sequence))).
            for length in reversed(shape):
                value = {'feature': value, 'length': int(length), '_type': 'Sequence'}
            out[key] = value
    return json.dumps({'info': {'features': out}})


def write_episode_parquet(path: Path, columns: dict, features: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    fields, arrays = [], []
    for key, feature in features.items():
        if feature['dtype'] == 'video':
            continue
        value_type = _arrow_type(pa, feature['dtype'])
        data = np.ascontiguousarray(columns[key], dtype=feature['dtype'])
        if list(feature['shape']) == [1]:
            arrays.append(pa.array(data.reshape(-1), type=value_type))
            fields.append(pa.field(key, value_type))
        else:
            # Fixed-size lists, nested for multi-dimensional features (innermost dimension first).
            array, arrow_type = pa.array(data.reshape(-1), type=value_type), value_type
            for width in reversed([int(v) for v in feature['shape']]):
                array = pa.FixedSizeListArray.from_arrays(array, width)
                arrow_type = pa.list_(arrow_type, width)
            arrays.append(array)
            fields.append(pa.field(key, arrow_type))
    schema = pa.schema(fields, metadata={'huggingface': huggingface_metadata(features)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), path, row_group_size=1000)


def write_sidecar(path: Path, frames: list[dict], *, episode_index: int, success: bool, stages: list[str],
                  articulation: list[str], objects: list[str]) -> list[str]:
    """``sim/chunk-*/episode_*.parquet``: simulator truth per exported frame (joined on episode/frame index)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    n = len(frames)

    def fixed(rows, width):
        flat = np.asarray(rows, dtype=np.float64).reshape(n * width)
        return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float64()), width)

    columns = {
        'episode_index': pa.array(np.full(n, episode_index, np.int64)),
        'frame_index': pa.array(np.arange(n, dtype=np.int64)),
        'sim.frame_index': pa.array([int(f['frame_index']) for f in frames], type=pa.int64()),
        'sim.time_s': pa.array([float(f['sim_time_s']) for f in frames], type=pa.float64()),
        'sim.physics_step': pa.array([int(f['physics_step']) for f in frames], type=pa.int64()),
        'sim.stage_id': pa.array([stages.index(f['stage']) if f.get('stage') in stages else -1 for f in frames],
                                 type=pa.int32()),
        'sim.success': pa.array([bool(f['success']) if 'success' in f else (k == n - 1 and success)
                                 for k, f in enumerate(frames)], type=pa.bool_()),
        'sim.base_pose_world': fixed([f['base_pose_world'] for f in frames], 7),
        'sim.joint_q_full': pa.array([list(map(float, f.get('joint_q_full') or [])) for f in frames],
                                     type=pa.list_(pa.float64())),
    }
    if all(f.get('hand_q_rad') is not None for f in frames):
        rows = [f['hand_q_rad'] for f in frames]
        if isinstance(rows[0], dict):
            rows = [[*r['left'], *r['right']] for r in rows]
        columns['sim.hand_q_rad'] = pa.array([list(map(float, r)) for r in rows], type=pa.list_(pa.float64()))
    if any(str(f.get('action_contract', '')).startswith('g1_inspire_reference_pd') for f in frames):
        # Keep the HF feature schema unchanged. Native policy actions alone
        # cannot reproduce an expert that overrides arm PD/force references.
        # Preserve the complete delivered hybrid packets, including transition
        # nulls, rather than relabeling last_action as the overridden action.
        hybrid_keys = ('action_contract', 'planner_command', 'arm_reference_applied',
                    'arm_contact_force_reference', 'inspire_cmd', 'g1_debug',
                    'sonic_motion_frame', 'sonic_motion_phase', 'body_control_mode',
                    'stance_reference_applied', 'stance_reference_target', 'stance_support_wrenches')
        if any('waist_reference_applied' in f for f in frames):
            hybrid_keys += ('waist_reference_applied',)
        if any('stance_support_allocation' in f for f in frames):
            hybrid_keys += ('stance_support_allocation',)
        for key in hybrid_keys:
            columns[f'sim.hybrid.{key}_json'] = pa.array([
                json.dumps(f.get(key), default=to_jsonable, separators=(',', ':')) for f in frames], type=pa.string())
    if articulation:
        columns['sim.articulation_q'] = fixed([[f['articulation_q'][name] for name in articulation] for f in frames],
                                              len(articulation))
    for label in objects:
        columns[f'sim.object_pose.{label}'] = fixed([f['object_pose'][label] for f in frames], 7)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, row_group_size=1000)
    return list(columns)


# -- videos ------------------------------------------------------------------------------------------------------------
def _pixel_channels(pix_fmt: str) -> int:
    if any(token in pix_fmt for token in ('gray', 'depth', 'monochrome')):
        return 1
    if 'rgba' in pix_fmt or 'yuva' in pix_fmt:
        return 4
    if 'rgb' in pix_fmt or 'yuv' in pix_fmt:
        return 3
    raise ExportError(f'unknown pixel format {pix_fmt}')


def video_info(path: Path) -> dict:
    """LeRobot ``get_video_info`` (video.* keys and has_audio) of an mp4."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        pix_fmt = stream.codec_context.pix_fmt
        return {'video.height': stream.height, 'video.width': stream.width,
                'video.codec': stream.codec_context.codec.canonical_name, 'video.pix_fmt': pix_fmt,
                'video.is_depth_map': False, 'video.fps': int(stream.base_rate),
                'video.channels': _pixel_channels(pix_fmt), 'has_audio': bool(container.streams.audio)}


def probe_video(path: Path) -> dict:
    """Stream format plus presentation timestamps (demuxed, not decoded)."""
    import av
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ExportError(f'{path}: no video stream')
        stream = container.streams.video[0]
        info = {'codec': stream.codec_context.codec.canonical_name, 'pix_fmt': stream.codec_context.pix_fmt,
                'width': stream.width, 'height': stream.height,
                'fps': float(stream.base_rate) if stream.base_rate else None,
                'time_base': stream.time_base, 'has_audio': bool(container.streams.audio)}
        info['pts'] = sorted(packet.pts for packet in container.demux(stream) if packet.pts is not None)
    info['frames'] = len(info['pts'])
    return info


def camera_frame_of_row(k: int, frame_fps: int, camera_fps: int) -> int:
    """The latest camera frame at or before recorded row k (episode_render.camera_frame_rows is the inverse)."""
    return k*camera_fps//frame_fps


def place_video(source: Path, target: Path, *, start: int, length: int, recorded: int, width: int, height: int,
                fps: int, camera_fps: int | None = None) -> str:
    """Copy the render when it already is the real format and frame-aligned, else transcode it the way GR00T's
    VideoWriter encodes (PyAV libx264 defaults, yuv420p). Returns 'copied' or 'transcoded'. ``camera_fps`` below
    ``fps``: the render holds the camera frames only and every row gets the latest one (images repeat, as in the
    official 50 Hz SONIC exporter with its 30 fps camera)."""
    info = probe_video(source)
    if (info['width'], info['height']) != (width, height):
        raise ExportError(f'{source}: {info["width"]}x{info["height"]}, the real format is {width}x{height}; '
                          f'render again with size {width} {height} (no rescaling here: it would change the camera)')
    if camera_fps and camera_fps != fps:
        expected = camera_frame_of_row(recorded - 1, fps, camera_fps) + 1
        if info['frames'] != expected or abs(info['fps'] - camera_fps) > 1e-6:
            raise ExportError(f'{source}: {info["frames"]} frames at {info["fps"]} fps; a {fps} Hz recording of '
                              f'{recorded} rows needs {expected} camera frames at {camera_fps} fps; render again')
        target.parent.mkdir(parents=True, exist_ok=True)
        _transcode(source, target, start=start, length=length, width=width, height=height, fps=fps,
                   select=[camera_frame_of_row(k, fps, camera_fps) for k in range(start, start + length)])
        return 'transcoded'
    if info['frames'] != recorded:
        raise ExportError(f'{source}: {info["frames"]} video frames for {recorded} recorded frames; render again')
    aligned = bool(info['pts']) and info['pts'][0] == 0 and all(
        abs(float(pts * info['time_base']) - k / fps) < 1e-6 for k, pts in enumerate(info['pts']))
    target.parent.mkdir(parents=True, exist_ok=True)
    if (start == 0 and info['codec'] == 'h264' and info['pix_fmt'] == 'yuv420p' and info['fps'] == fps
            and aligned and not info['has_audio']):
        shutil.copyfile(source, target)
        return 'copied'
    _transcode(source, target, start=start, length=length, width=width, height=height, fps=fps)
    return 'transcoded'


def _transcode(source: Path, target: Path, *, start: int, length: int, width: int, height: int, fps: int,
               select: list[int] | None = None) -> None:
    import av
    if select is not None:  # output frame i shows source frame select[i] (non-decreasing; repeats allowed)
        _transcode_selected(source, target, select, width=width, height=height, fps=fps)
        return
    written = 0
    with av.open(str(source)) as reader:
        output = av.open(str(target), mode='w', format='mp4', options={'movflags': '+faststart'})
        try:
            stream = output.add_stream('h264', rate=fps)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            for index, frame in enumerate(reader.decode(reader.streams.video[0])):
                if index < start:
                    continue
                if written == length:
                    break
                image = av.VideoFrame.from_ndarray(frame.to_ndarray(format='rgb24'), format='rgb24')
                image.pts, image.time_base = written, Fraction(1, fps)
                for packet in stream.encode(image):
                    output.mux(packet)
                written += 1
            for packet in stream.encode():
                output.mux(packet)
        finally:
            output.close()
    if written != length:
        raise ExportError(f'{source}: decoded {written} frames from {start}, expected {length}')


def _transcode_selected(source: Path, target: Path, select: list[int], *, width: int, height: int, fps: int) -> None:
    import av
    if any(b < a for a, b in zip(select, select[1:])):
        raise ExportError('camera frame selection must not go backwards')
    written = 0
    with av.open(str(source)) as reader:
        output = av.open(str(target), mode='w', format='mp4', options={'movflags': '+faststart'})
        try:
            stream = output.add_stream('h264', rate=fps)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            for index, frame in enumerate(reader.decode(reader.streams.video[0])):
                if written == len(select):
                    break
                if index < select[written]:
                    continue
                pixels = frame.to_ndarray(format='rgb24')
                while written < len(select) and select[written] == index:
                    image = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                    image.pts, image.time_base = written, Fraction(1, fps)
                    for packet in stream.encode(image):
                        output.mux(packet)
                    written += 1
            for packet in stream.encode():
                output.mux(packet)
        finally:
            output.close()
    if written != len(select):
        raise ExportError(f'{source}: wrote {written} rows, expected {len(select)}')


# -- the export --------------------------------------------------------------------------------------------------------
def _load_episode(run_dir: Path, seed: int) -> dict:
    directory = run_dir / EPISODES_DIR / str(seed)
    for name in (RESULT_FILE, QA_FILE, FRAMES_FILE):
        if not (directory / name).exists():
            raise ExportError(f'{directory}: {name} missing (seed {seed} is in seed.txt)')
    result = json.loads((directory / RESULT_FILE).read_text())
    qa = json.loads((directory / QA_FILE).read_text())
    if not qa.get('accepted'):
        raise ExportError(f'{directory}: listed in seed.txt but qa.json is not accepted ({qa.get("failed")})')
    if not result.get('instruction'):
        raise ExportError(f'{directory}: result.json has no task instruction')
    return {'seed': seed, 'dir': directory, 'result': result, 'qa': qa}


def _cameras(directory: Path) -> tuple[dict | None, str]:
    path = directory / 'cameras.json'  # written by the offline renderer when it knows K and the mounts
    if path.exists():
        return json.loads(path.read_text()), 'from the offline renderer (cameras.json)'
    return None, ('unknown: the renderer wrote no cameras.json; sim head and chest cameras are D455 mounts on '
                  'torso_link, not calibrated against the real cameras')


def export_run(run_dir, *, out_dir=None, overwrite: bool = False, schema_path=None, log=print) -> dict:
    """Export the accepted episodes of ``run_dir`` (``data/<task>/<config>``) to ``<run_dir>/lerobot``."""
    run_dir = Path(run_dir).resolve()
    schema = load_schema(schema_path)
    video_keys = schema['video_keys']
    seeds = sorted(set(read_seeds(run_dir)))  # episode order by seed: independent of shard timing
    if not seeds:
        raise ExportError(f'{run_dir}: seed.txt lists no accepted episodes (collect first: bash scripts/hb.sh collect)')
    episodes = [_load_episode(run_dir, seed) for seed in seeds]
    rates = {int((json.loads((ep['dir'] / 'metadata.json').read_text()) if (ep['dir'] / 'metadata.json').exists()
                  else {}).get('frame_fps') or schema['fps']) for ep in episodes}
    if len(rates) != 1:
        raise ExportError(f'{run_dir}: episodes recorded at different rates {sorted(rates)}; export them apart')
    frame_fps = rates.pop()
    if frame_fps != int(schema['fps']):
        # official SONIC layout (run_data_exporter.py, 50 Hz rows and a 30 fps camera): rows at the recording rate,
        # each with the latest camera image; the renders stay at the schema's camera rate
        features = deepcopy(schema['features'])
        for key in video_keys.values():
            features[key]['info']['video.fps'] = frame_fps  # the videos carry one image per row
        schema = dict(schema, fps=frame_fps, camera_fps=int(schema['fps']), features=features)
    missing = [f'{ep["dir"].relative_to(run_dir)}/{view}.mp4' for ep in episodes for view in video_keys
               if not (ep['dir'] / f'{view}.mp4').exists()]
    if missing:
        task, config = run_dir.parent.name, run_dir.name
        raise MissingVideosError(
            f'{len(missing)} rendered videos missing for the accepted episodes of {run_dir}: {", ".join(missing[:6])}'
            f'{" ..." if len(missing) > 6 else ""}. Render them first: bash scripts/hb.sh render {task} {config}')
    target = Path(out_dir).resolve() if out_dir else run_dir / EXPORT_DIR
    if target.exists() and not overwrite:
        raise ExportError(f'{target} exists; pass --overwrite to rebuild it from the episodes')
    staging = target.with_name(f'{target.name}.tmp-{datetime.now():%Y%m%d_%H%M%S_%f}')
    staging.mkdir(parents=True)
    try:
        summary = _write_dataset(staging, run_dir, episodes, schema, log=log)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
    summary['out_dir'] = str(target)
    log(f'[export] {summary["episodes"]} episodes, {summary["frames"]} frames -> {target}')
    return summary


def _copy_hybrid_references(episode_dir: Path, root: Path, episode_index: int) -> dict:
    """Bundle the exact non-policy inputs required to interpret a hybrid sidecar."""
    source = episode_dir.resolve().parents[1]
    # Fresh-process collection can own a different contract/reference set per
    # episode. Keep the established run-level contract's precedence unchanged.
    if not (source/'action_contract.json').is_file():
        source = episode_dir.resolve()
    contract_path = source/'action_contract.json'
    if not contract_path.is_file():
        raise ExportError(f'{episode_dir}: hybrid recording has no authoritative action_contract.json')
    contract = json.loads(contract_path.read_text())
    names = ['action_contract.json']
    if (source/'task_config.yaml').exists():
        names.append('task_config.yaml')
    if contract.get('motion_reference_file'):
        names.append(contract['motion_reference_file'])
    names.extend(contract.get('additional_reference_files', []))
    names = list(dict.fromkeys(names))
    destination = root/'sim'/'references'/f'episode_{episode_index:06d}'
    destination.mkdir(parents=True)
    files = {}
    for name in names:
        path = (source/name).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ExportError(f'{episode_dir}: missing or external hybrid reference {name}')
        target = destination/path.name
        shutil.copy2(path,target)
        files[str(target.relative_to(root))] = hashlib.sha256(target.read_bytes()).hexdigest()
    return dict(files_sha256=files, native_policy_action_is_complete=False,
                interpretation='action.wbc and action.motion_token retain native SONIC semantics. '
                'Delivered arm/stance PD and force overrides plus native motion telemetry are in sim.hybrid.*_json. '
                'Use these packets and the bundled reference/contract for hybrid replay or motor supervision.')


def _write_dataset(root: Path, run_dir: Path, episodes: list[dict], schema: dict, *, log) -> dict:
    features, fps, chunk_size = schema['features'], int(schema['fps']), int(schema['chunks_size'])
    video_keys = schema['video_keys']
    fk = EefFk(schema['eef_fk'], features['observation.state']['names'])
    tasks: list[str] = []
    meta_episodes, meta_stats, meta_sim = [], [], []
    total, sources = 0, Counter()
    for episode_index, ep in enumerate(episodes):
        result, frames = ep['result'], read_jsonl(ep['dir'] / FRAMES_FILE)
        start = first_complete_frame(frames, schema.get('robot', 'g1_inspire'))
        complete = frames[start:]
        instruction = result['instruction']
        if instruction not in tasks:
            tasks.append(instruction)
        chunk = episode_index // chunk_size
        columns, notices = build_episode(complete, schema, fk, episode_index=episode_index, index_offset=total,
                                         task_index=tasks.index(instruction))
        names = {'episode_chunk': chunk, 'episode_index': episode_index}
        write_episode_parquet(root / schema['data_path'].format(**names), columns, features)
        stages = list(result.get('recording', {}).get('stages') or [])
        stages += [s for s in dict.fromkeys(f.get('stage') for f in complete) if s is not None and s not in stages]
        articulation = sorted(complete[0].get('articulation_q') or {})
        objects = sorted(complete[0].get('object_pose') or {})
        sidecar_columns = write_sidecar(root / SIM_PATH.format(**names), complete, episode_index=episode_index,
                                        success=bool(result.get('success')), stages=stages,
                                        articulation=articulation, objects=objects)
        video_source = {}
        hybrid = any(str(f.get('action_contract', '')).startswith('g1_inspire_reference_pd') for f in complete)
        hybrid_references = _copy_hybrid_references(ep['dir'], root, episode_index) if hybrid else None
        for view, key in video_keys.items():
            height, width = features[key]['shape'][:2]
            video_source[view] = place_video(
                ep['dir'] / f'{view}.mp4', root / schema['video_path'].format(video_key=key, **names),
                start=start, length=len(complete), recorded=len(frames), width=width, height=height, fps=fps,
                camera_fps=schema.get('camera_fps'))
            sources[video_source[view]] += 1
        meta_episodes.append({'episode_index': episode_index, 'tasks': [instruction], 'length': len(complete)})
        meta_stats.append({'episode_index': episode_index, 'stats': episode_stats(columns)})
        cameras, camera_note = _cameras(ep['dir'])
        qa = ep['qa']
        meta_sim.append({
            'episode_index': episode_index, 'seed': ep['seed'], 'task': result.get('task'),
            'config': result.get('config'), 'scene': result.get('scene'), 'instruction': instruction,
            'source_episode': str(ep['dir'].relative_to(run_dir)), 'length': len(complete),
            'trimmed_leading_frames': start, 'levels': result.get('levels'),
            'randomization': result.get('randomization'),
            'config_sha256': {'task': result.get('task_config_sha256'),
                              'collect': result.get('collect_config_sha256'),
                              'lerobot_schema': schema.get('source', {}).get('info_json_sha256')},
            'provenance': result.get('provenance'), 'cameras': cameras, 'camera_note': camera_note,
            'checker': {'success': result.get('success'), 'reward': result.get('reward'),
                        'predicates': result.get('predicates'), 'score': result.get('score'),
                        'qa_accepted': qa.get('accepted'),
                        'qa': {name: check.get('passed') for name, check in qa.get('checks', {}).items()},
                        'pending_manual': [item['check'] for item in qa.get('pending_manual', [])]},
            'stages': stages, 'articulation_joints': articulation, 'object_labels': objects,
            'sidecar_columns': sidecar_columns, 'video_source': video_source,
            'action_contracts': sorted({f['action_contract'] for f in complete if f.get('action_contract')}),
            'native_policy_action_is_complete': not any(
                str(f.get('action_contract', '')).startswith('g1_inspire_reference_pd') for f in complete),
            'hybrid_references': hybrid_references,
            'sim_time_s': [complete[0].get('sim_time_s'), complete[-1].get('sim_time_s')], 'notices': notices})
        total += len(complete)
        log(f'[export] episode {episode_index} (seed {ep["seed"]}): {len(complete)} frames'
            + (f', {start} leading frames trimmed' if start else '')
            + f', videos {", ".join(f"{v} {m}" for v, m in video_source.items())}')
    for key in video_keys.values():  # LeRobot's update_video_info reads episode 0; it must equal the real info
        probed = video_info(root / schema['video_path'].format(episode_chunk=0, episode_index=0, video_key=key))
        if probed != features[key]['info']:
            raise ExportError(f'{key}: exported video info {probed} differs from the real {features[key]["info"]}')
    first = episodes[0]['result']
    info = {'codebase_version': schema['codebase_version'], 'robot_type': schema['robot_type'],
            'total_episodes': len(episodes), 'total_frames': total, 'total_tasks': len(tasks),
            'total_videos': len(episodes) * len(video_keys), 'total_chunks': (len(episodes) - 1) // chunk_size + 1,
            'chunks_size': chunk_size, 'fps': fps, 'splits': {'train': f'0:{len(episodes)}'},
            'data_path': schema['data_path'], 'video_path': schema['video_path'], 'features': deepcopy(features),
            'script_config': {**schema['script_config_sim'], 'task': first.get('task'),
                              'collect_config': first.get('config'), 'scene': first.get('scene'),
                              'task_description': first.get('instruction', ''),
                              'git_commit': (first.get('provenance') or {}).get('git_commit')},
            'discarded_episode_indices': []}
    meta = root / 'meta'
    meta.mkdir(parents=True, exist_ok=True)
    (meta / 'info.json').write_text(json.dumps(info, indent=4, ensure_ascii=False))
    (meta / 'modality.json').write_text(json.dumps(schema['modality'], indent=4))
    _write_jsonl(meta / 'tasks.jsonl', [{'task_index': i, 'task': task} for i, task in enumerate(tasks)])
    _write_jsonl(meta / 'episodes.jsonl', meta_episodes)
    _write_jsonl(meta / 'episodes_stats.jsonl', meta_stats)
    _write_jsonl(meta / 'sim_episodes.jsonl', meta_sim)
    return {'episodes': len(episodes), 'frames': total, 'tasks': tasks, 'video_sources': dict(sources)}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=to_jsonable) + '\n')
