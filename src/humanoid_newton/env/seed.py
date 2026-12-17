"""Episode seeds and randomization levels L0-L3 for v2 tasks (RoboTwin seed search, RoboDojo seed manager).

An episode is ``(task id, seed, levels)``. ``episode_rng`` gives a task its own reproducible random streams for
anything an expert samples. ``resolve_episode`` samples the task's randomization through
``runtime/task_randomization.py`` (levels, ``LIMITS``, validation, one RNG stream per task, scene, seed and level),
so a v2 task draws the same values as a legacy prototype with the same layout, seed and level.

A v2 episode reset restores the saved start state instead of rebuilding the scene (scene built once per
process). L1 (free object pose) and L3 (robot start) apply at that soft reset. L0 (appearance) and L2 (support
height) change the built scene; a soft reset skips them and says so in ``notices`` (falling back with a notice
instead of raising).
"""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np

from humanoid_newton.runtime.task_randomization import LEVELS, combination_name, parse_levels, resolve_task_episode

SOFT_RESET_LEVELS = ('L1', 'L3')
REBUILD_LEVELS = ('L0', 'L2')
LEVEL_NAMES = {'L0': 'appearance', 'L1': 'object pose', 'L2': 'support height', 'L3': 'robot start'}


def check_seed(seed) -> int:
    """Episode seeds are non-negative integers (``task_randomization`` rejects anything else)."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f'Episode seed must be a non-negative integer, got {seed!r}')
    return int(seed)


def episode_rng(task_id: str, seed: int, stream: str = 'episode') -> np.random.Generator:
    """Reproducible generator for one episode of a task; named streams stay independent of each other."""
    digest = hashlib.sha256(f'episode_rng/v1/{task_id}/{check_seed(seed)}/{stream}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def task_levels(task_config: dict) -> tuple[str, ...]:
    """The randomization levels a task defines, in L0-L3 order."""
    return tuple(level for level in LEVELS if level in (task_config.get('randomization') or {}))


@lru_cache(maxsize=None)
def _scene(scene_id: str) -> dict:
    # Read-only here: task_scene_layout deep-copies the scene before applying a layout.
    from .registry import load_scene_config
    return load_scene_config(scene_id)


def _quat_wxyz(rotation_deg) -> list[float]:
    """Extrinsic XYZ degrees (the scene ``rotation_deg`` convention) -> quaternion (w, x, y, z)."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_euler('xyz', rotation_deg, degrees=True).as_quat()
    return [float(w), float(x), float(y), float(z)]


def resolve_episode(task_config: dict, seed: int, levels=()) -> dict:
    """Robot start and free-body poses of one episode, plus the sampled values and notices.

    ``levels``: tokens such as ``['L1', 'L3']`` or ``['L1+L3']``; unknown names raise. Requested levels that need
    a scene rebuild (L0, L2) or that the task does not define are skipped with a notice. Returns
    ``robot_start`` (``position_xy_m``, ``yaw_deg`` and ``position_m`` with the scene's root height: the layout
    start, or the scene's start without one, moved by L3), ``free_bodies`` (task instances moved by L1, keyed by
    the layout instance name: ``position_m`` of the asset origin, ``rotation_deg``, ``quat_wxyz`` and the L1
    ``delta``; empty without L1), ``values`` (what ``task_randomization`` sampled), ``levels`` (applied),
    ``requested_levels`` and ``notices``.
    """
    from .registry import layout_task
    seed = check_seed(seed)
    requested = parse_levels([levels] if isinstance(levels, str) else levels)
    defined = task_levels(task_config)
    applied, notices = [], []
    for level in requested:
        if level in REBUILD_LEVELS:
            notices.append(f'{level} ({LEVEL_NAMES[level]}) needs a scene rebuild; skipped at soft reset')
        elif level not in defined:
            notices.append(f'{level} ({LEVEL_NAMES[level]}) is not defined by task {task_config["id"]}; skipped')
        else:
            applied.append(level)
    scene_id = task_config['scene']
    result = resolve_task_episode(_scene(scene_id), layout_task(task_config), seed=seed, levels=applied)
    pose = result['robot_initial_pose']
    robot_start = dict(position_xy_m=[float(v) for v in pose['position'][:2]],
                       yaw_deg=float(pose.get('rotation_deg', [0., 0., 0.])[2]),
                       position_m=[float(v) for v in pose['position']])
    episode = result['task_episode']
    free_bodies = {}
    instances = {item['name']: item for item in result.get('instances', [])}
    for name, delta in episode['values'].get('L1', {}).items():
        if name in instances:
            position, rotation = instances[name]['position_m'], instances[name]['rotation_deg']
        else:  # a household prop (archived home scenes): its centre on the support, yaw only
            position = result['household_prop_positions_m'][name]
            rotation = [0., 0., result['household_prop_yaw_deg'][name]]
        free_bodies[name] = dict(position_m=[float(v) for v in position], rotation_deg=[float(v) for v in rotation],
                                 quat_wxyz=_quat_wxyz(rotation), delta=dict(delta))
    return dict(task_id=task_config['id'], scene_id=scene_id, seed=seed, requested_levels=list(requested),
                levels=list(applied), combination=combination_name(applied), robot_start=robot_start,
                free_bodies=free_bodies, values=episode['values'], attempts=episode['attempts'],
                rejections=episode['rejections'], notices=notices)
