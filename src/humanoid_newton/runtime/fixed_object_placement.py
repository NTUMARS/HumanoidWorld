"""Seeded placement of a task's fixed alignment prop before scene construction.

Occupancy comes from registered collision USDs, retained fixed assets and task
collision corrections. Projecting obstacles into XY also excludes space under
furniture. This is an initial-placement check, not a trajectory geometry audit.
"""
from copy import deepcopy
from functools import lru_cache
from itertools import product
import hashlib
import math

import numpy as np
from scipy.spatial.transform import Rotation


def _corners(bounds):
    return np.array(list(product(*zip(*bounds))), dtype=float)


def _transform_bounds(bounds, position, rotation):
    points = Rotation.from_euler('xyz', rotation, degrees=True).apply(_corners(bounds)) + position
    return np.array([points.min(axis=0), points.max(axis=0)])


@lru_cache(maxsize=128)
def _usd_bounds(path, individual=False):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError(f'Cannot open placement occupancy source: {path}')
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    result = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Boundable):
            continue
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
        if extent is None or len(extent) != 2:
            continue
        matrix = np.array(transforms.GetLocalToWorldTransform(prim))
        corners = _corners(np.array(extent, dtype=float))
        world = np.c_[corners, np.ones(len(corners))] @ matrix
        bounds = np.array([world[:, :3].min(axis=0), world[:, :3].max(axis=0)])
        if np.isfinite(bounds).all():
            result.append((str(prim.GetPath()), bounds))
    if result and not individual:
        all_bounds = np.array([row[1] for row in result])
        result = [('asset', np.array([all_bounds[:, 0].min(axis=0), all_bounds[:, 1].max(axis=0)]))]
    if not result:
        raise ValueError(f'No finite geometry bounds in placement occupancy source: {path}')
    return result


def _asset_bounds(asset_id):
    from .project_catalog import asset_file, asset_metadata
    files = asset_metadata(asset_id)['files']
    field = next((k for k in ('newton_usd', 'visual_usd') if k in files), None)
    if field is None:
        raise ValueError(f'No registered USD bounds for placement obstacle {asset_id}')
    return _usd_bounds(str(asset_file(asset_id, field)))[0][1]


def placement_obstacles(config, target_name):
    from .project_catalog import asset_file
    from .task_scene_layout import apply_task_scene_layout
    from humanoid_newton.env.registry import layout_task, load_scene_config
    scene = apply_task_scene_layout(load_scene_config(config['scene']), layout_task(config))
    obstacles = []
    source = asset_file(scene['background_asset'], scene['collision_field'])
    for name, bounds in _usd_bounds(str(source), individual=True):
        # Floor contact is intentional. Keep all other heights, including tabletops.
        if bounds[1, 2] > .01:
            obstacles.append(('scan:' + name, bounds))
    for item in scene.get('collision_corrections', []):
        center, half = np.array(item['position_m']), np.array(item['half_extents_m'])
        obstacles.append(('correction:' + item['name'], np.array([center-half, center+half])))
    items = [*scene.get('fixed_objects', []), *scene.get('instances', [])]
    if scene.get('articulated'):
        items.append(scene['articulated'])
    for item in items:
        if item['name'] == target_name:
            continue
        # An optional uniform instance `scale` (about the asset origin) scales its footprint too; 1 when absent.
        bounds = _transform_bounds(_asset_bounds(item['asset_id']) * float(item.get('scale', 1.)), item['position_m'],
                                   item.get('rotation_deg', [0., 0., 0.]))
        obstacles.append((item['name'], bounds))
    return obstacles


def overlapping(bounds, obstacles):
    """Names whose complete horizontal bounds overlap the candidate footprint."""
    bounds = np.asarray(bounds)
    return [name for name, other in obstacles
            if np.all(bounds[0, :2] < other[1, :2]) and np.all(bounds[1, :2] > other[0, :2])]


def resolve_fixed_alignment(config, seed, levels=('L1', 'L3')):
    """Copy the config with the box resolved relative to the actual sampled cart.

    Same seed/levels reproduces the pose; robot/cart RNG streams are unchanged.
    No geometry or physics is altered. The resolved config must build a new scene.
    """
    spec = config.get('expert', {}).get('alignment_placement')
    if spec is None:
        return config
    from humanoid_newton.env.seed import resolve_episode, episode_rng
    from .project_catalog import asset_file
    result = deepcopy(config)
    name = config['expert']['alignment_reference']
    box = next(i for i in result['layout']['add_fixed_objects'] if i['name'] == name)
    cart_name = spec['relative_to']
    cart = next(i for i in config['layout']['add_instances'] if i['name'] == cart_name)
    sampled = resolve_episode(config, int(seed), levels)['free_bodies'].get(cart_name, cart)
    center = np.array(sampled['position_m'], dtype=float)
    yaw = math.radians(sampled['rotation_deg'][2])
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([forward[1], -forward[0]])
    obstacles = placement_obstacles(config, name)
    box_local = _asset_bounds(box['asset_id'])
    rng = episode_rng(config['id'], int(seed), 'fixed_alignment_placement/v1')
    rejections = {}
    for attempt in range(1, int(spec['max_attempts'])+1):
        distance = float(rng.uniform(*spec['forward_m']))
        lateral = float(rng.uniform(*spec['side_distance_m'])) * (1 if spec.get('side') == 'right' else int(rng.choice([-1, 1])))
        position = [*(center[:2] + distance*forward + lateral*right), box['position_m'][2]]
        bounds = _transform_bounds(box_local, position, box['rotation_deg'])
        blocked = overlapping(bounds, obstacles)
        if blocked:
            for obstacle in blocked:
                rejections[obstacle] = rejections.get(obstacle, 0) + 1
            continue
        box['position_m'] = [float(v) for v in position]
        source = asset_file(box['asset_id'], 'newton_usd')
        result['expert']['resolved_alignment_placement'] = dict(
            seed=int(seed), relative_to=cart_name, cart_position_m=center.tolist(),
            cart_yaw_deg=math.degrees(yaw), forward_m=distance, signed_right_m=lateral,
            position_m=box['position_m'], world_bounds_m=bounds.tolist(), attempt=attempt,
            rejected_obstacles=rejections, occupancy_obstacles=len(obstacles),
            box_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            check='Initial full XY footprint against registered room/asset bounds and table corrections; '
                  'not a trajectory geometry audit')
        return result
    raise ValueError(f'No non-overlapping alignment box placement for seed {seed}: {rejections}')
