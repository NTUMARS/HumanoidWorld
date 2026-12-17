"""Per-episode task randomization levels L0-L3 on a task-owned scene layout; configuration only.

A task layout (``task['scene_layouts'][scene_id]``) may carry ``randomization``. Each level is an
independent factor group, enabled per episode:

- ``L0`` appearance: ``textures`` maps scene primitive names to allowed surface textures (``plain``,
  ``marble``, ``wood``, ``floor``, ``fabric``; ``plain`` shows the flat material), ``materials`` maps them
  to allowed material names (colour and roughness), ``light_intensity_scale`` is a ``[low, high]`` factor
  on the dome light. Visual only.
- ``L1`` object poses: ``objects`` maps task object names (``household_props`` or ``add_instances``)
  to ``{"xy_m": [dx, dy], "yaw_deg": d}`` half-ranges around the layout pose; an axis may instead be an
  interval ``[low, high]`` (low <= 0 <= high: one-sided spreads). Optional: ``limit_xy_m`` caps this task's object
  ranges instead of ``LIMITS``; ``spacing_exempt`` lists task objects
  left out of the origin-spacing check (a cart whose tier the object stands on); ``carry`` maps a carrier task object
  (translation only) to the task objects standing on it, which take its offset on top of their own (e.g. a cart's
  start randomized with an object riding on its top tier).
- ``L2`` work-surface height: ``supports`` lists ``{"kind", "name", "dz_m": [choices], "with": [...],
  "with_instances": [...]}``; one choice moves the support, the listed attached parts and the task
  instances resting on it. Household props follow the support top automatically.
- ``L3`` robot start: ``robot`` is ``{"xy_m": [dx, dy], "yaw_deg": d}`` around the layout ``robot_start``,
  or around the scene's ``robot_initial_pose`` when the layout sets none.

Levels combine: an episode enables any subset of the levels the task defines, written ``L1+L2`` for a
pair. ``level_combinations`` lists the pairs (or another size); ``python -m
humanoid_newton.runtime.task_randomization <task> [size]`` prints them with launch arguments.

XY ranges default to the conservative fixed-standing caps in ``LIMITS``. A task may
explicitly set ``xy_limit_m`` on an L1 object or L3 robot range for a wider
walking domain; this finite, nonnegative scalar changes only that range's XY cap,
not its yaw cap or other tasks. It is configuration validation, not physical qualification.
An episode is ``(task, scene, seed, levels)``; each level draws from its own RNG stream, so
enabling one level never changes another level's values. A sample whose objects leave their support
or crowd each other is rejected and redrawn; the scene records every resolved value and rejection.
"""
from copy import deepcopy
import hashlib
import math

import numpy as np

from .task_scene_layout import apply_task_scene_layout

LEVELS = ('L0', 'L1', 'L2', 'L3')
LIMITS = dict(object_xy_m=.20, object_yaw_deg=30., support_dz_m=.02, support_dz_step_m=.005,
              robot_xy_m=.20, robot_yaw_deg=20., light_scale=(.6, 1.5))
OBJECT_SPACING_M = .08  # randomized task objects keep at least this distance between origins
MAX_ATTEMPTS = 50


def parse_levels(tokens):
    """Levels from CLI tokens: ``['L1', 'L2']`` or a combination written ``['L1+L2']`` (both forms mix)."""
    levels = [part for token in tokens for part in str(token).split('+') if part]
    if set(levels) - set(LEVELS) or len(set(levels)) != len(levels):
        raise ValueError(f'Levels must be distinct members of {LEVELS}, optionally joined with +: {tokens}')
    return tuple(sorted(levels, key=LEVELS.index))


def combination_name(levels):
    return '+'.join(sorted(levels, key=LEVELS.index)) or 'none'


def level_combinations(task, scene_id, size=2):
    """All combinations of ``size`` levels the task defines for the scene, e.g. the six pairs of L0-L3."""
    from itertools import combinations
    spec = task.get('scene_layouts', {}).get(scene_id, {}).get('randomization', {})
    return [combination for combination in combinations([level for level in LEVELS if level in spec], size)]


def _finite(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


# Optional evaluation-only keys (A10 generalization category B); all are off by default.
# ``randomization.limits`` widens LIMITS for that one task (keys of LIMITS; robot/object xy and yaw only).
# L3 ``face_object``: the robot yaw points at that task instance's sampled position (plus the yaw noise).
# L3 ``min_object_distance_m``: {instance: metres}; an L1 draw that leaves the robot start closer than this to
# the instance's sampled origin is rejected and redrawn like any other rejected sample.
LIMIT_OVERRIDES = ('object_xy_m', 'object_yaw_deg', 'robot_xy_m', 'robot_yaw_deg')
L3_EXTRA_FIELDS = {'face_object', 'min_object_distance_m'}


def _limits(spec):
    override = spec.get('limits', {}) if isinstance(spec, dict) else {}
    if (not isinstance(override, dict) or set(override) - set(LIMIT_OVERRIDES)
            or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in override.values())):
        raise ValueError(f'randomization limits may override only {LIMIT_OVERRIDES} with positive numbers')
    return {**LIMITS, **override}


def _half_ranges(spec, xy_limit, yaw_limit, what, extra=frozenset()):
    if not isinstance(spec, dict) or set(spec) - {'xy_m', 'yaw_deg', 'sample', 'band_m', 'corner_cut', 'xy_limit_m',
                                                     'position_distribution', 'radius_m'} - set(extra) \
            or spec.get('sample', 'endpoints') not in ('endpoints', 'cut_boundary'):
        raise ValueError(f'{what} needs xy_m and/or yaw_deg half-ranges (and the trial-only sample: endpoints, band_m)')
    if 'corner_cut' in spec and not (type(spec['corner_cut']) in (int, float) and 1. < spec['corner_cut'] <= 3.):
        raise ValueError(f'{what} corner_cut must be a number in (1, 3]')
    if spec.get('sample') == 'cut_boundary' and 'corner_cut' not in spec:
        raise ValueError(f'{what} sample: cut_boundary needs corner_cut')
    xy_limit = spec.get('xy_limit_m', xy_limit)  # a task-specific range of this one object / the robot
    if not _finite([xy_limit]) or xy_limit < 0:
        raise ValueError(f'{what} xy_limit_m must be finite and nonnegative')
    band = spec.get('band_m', [0., 0.])
    if ('band_m' in spec and 'sample' not in spec) or not isinstance(band, list) or len(band) != 2 or not _finite(band) or min(band) < 0:
        raise ValueError(f'{what} band_m must be two non-negative numbers, with sample: endpoints')
    xy = spec.get('xy_m', [0., 0.])
    yaw = spec.get('yaw_deg', 0.)
    if not isinstance(xy, list) or len(xy) != 2:
        raise ValueError(f'{what} ranges must be finite numbers')
    flat = []
    for axis in xy:  # a half-range, or an interval [low, high] with low <= 0 <= high
        if isinstance(axis, list):
            if len(axis) != 2 or not _finite(axis) or not axis[0] <= axis[1]:
                raise ValueError(f'{what} interval must be [low, high] with low <= high')
            flat += [abs(axis[0]), abs(axis[1])]
        else:
            flat.append(axis)
    if not _finite([*flat, yaw]):
        raise ValueError(f'{what} ranges must be finite numbers')
    if any(not 0 <= v <= xy_limit for v in flat) or not 0 <= yaw <= yaw_limit:
        raise ValueError(f'{what} range exceeds the G1 limit ({xy_limit} m, {yaw_limit} deg)')


def validate_task_randomization(spec, layout):
    """Structural and limit checks; object, support and robot names must exist in the layout."""
    # The frozen parcel snapshots bind the original L3 schema by digest.
    if isinstance(spec, dict) and 'xy_limits_m' in spec:
        xy = spec['xy_limits_m']
        if not isinstance(xy, dict) or set(xy) != {'L3'} or 'limits' in spec:
            raise ValueError('xy_limits_m requires just L3 and cannot be combined with limits')
        spec = dict(spec)
        spec['limits'] = {'robot_xy_m': spec.pop('xy_limits_m')['L3']}
    if not isinstance(spec, dict) or set(spec) - set(LEVELS) - {'limits'}:
        raise ValueError(f'Randomization levels must be among {LEVELS}')
    limits = _limits(spec)
    l0 = spec.get('L0', {})
    if not isinstance(l0, dict) or set(l0) - {'textures', 'materials', 'light_intensity_scale'}:
        raise ValueError('L0 takes textures, materials and light_intensity_scale')
    from humanoid_newton.assets.usd_materials import TEXTURE_CHOICES
    for name, choices in l0.get('textures', {}).items():
        if not isinstance(choices, list) or not choices or set(choices) - set(TEXTURE_CHOICES):
            raise ValueError(f'L0 textures for {name} must be among {TEXTURE_CHOICES}')
    from humanoid_newton.engine.home_scene import MATERIALS
    for name, choices in l0.get('materials', {}).items():
        if not isinstance(choices, list) or not choices or set(choices) - MATERIALS.keys():
            raise ValueError(f'L0 materials for {name} must be known material names')
    if 'light_intensity_scale' in l0:
        low, high = l0['light_intensity_scale']
        if not _finite([low, high]) or not LIMITS['light_scale'][0] <= low <= high <= LIMITS['light_scale'][1]:
            raise ValueError('L0 light_intensity_scale must lie within the allowed range')
    objects = {*layout.get('household_props', {}), *(item['name'] for item in layout.get('add_instances', [])),
               *(item['name'] for item in layout.get('add_fixed_objects', []))}  # fixed props too
    l1 = spec.get('L1', {})
    if not isinstance(l1, dict) or set(l1) - {'objects', 'limit_xy_m', 'spacing_exempt', 'carry'}:
        raise ValueError('L1 takes objects (and the optional limit_xy_m, spacing_exempt, carry)')
    carry = l1.get('carry', {})
    riders = [name for names in carry.values() for name in (names if isinstance(names, list) else [None])]
    if (not isinstance(carry, dict) or None in riders or len(riders) != len(set(riders)) or set(riders) - objects
            or set(riders) & set(carry)):
        raise ValueError('L1 carry maps a carrier to a list of task objects; each object rides one carrier, carriers ride none')
    for carrier in carry:
        if carrier not in l1.get('objects', {}) or l1['objects'][carrier].get('yaw_deg', 0.) != 0.:
            raise ValueError(f'L1 carrier must be an L1 object randomized by translation only (yaw_deg 0): {carrier}')
    limit = l1.get('limit_xy_m', limits['object_xy_m'])
    if not _finite([limit]) or limit <= 0:
        raise ValueError('L1 limit_xy_m must be a positive number')
    if not isinstance(l1.get('spacing_exempt', []), list) or set(l1.get('spacing_exempt', [])) - objects:
        raise ValueError('L1 spacing_exempt must name task objects of the layout')
    for name, ranges in l1.get('objects', {}).items():
        if name not in objects:
            raise ValueError(f'L1 object is not a task object of the layout: {name}')
        _half_ranges(ranges, limit, limits['object_yaw_deg'], f'L1 {name}', {'with_instances'})
        carried = ranges.get('with_instances', [])  # instances standing on this object (B17: mugs on the tray)
        if (not isinstance(carried, list) or name in carried
                or set(carried) - {item['name'] for item in layout.get('add_instances', [])}):
            raise ValueError(f'L1 {name} with_instances must name other task instances of the layout')
    l2 = spec.get('L2', {})
    if not isinstance(l2, dict) or set(l2) - {'supports'}:
        raise ValueError('L2 takes supports')
    instances = {item['name'] for item in layout.get('add_instances', [])}
    for support in l2.get('supports', []):
        if (not isinstance(support, dict) or set(support) - {'kind', 'name', 'dz_m', 'with', 'with_instances'}
                or support.get('kind') not in ('primitive', 'furniture') or not support.get('name')):
            raise ValueError(f'L2 support needs kind (primitive/furniture), name and dz_m: {support}')
        choices = support.get('dz_m')
        step = LIMITS['support_dz_step_m']
        if (not isinstance(choices, list) or not choices or not _finite(choices)
                or any(abs(v) > LIMITS['support_dz_m'] + 1e-9 or abs(v/step - round(v/step)) > 1e-6 for v in choices)):
            raise ValueError(f'L2 dz_m choices must be multiples of {step} m within +-{LIMITS["support_dz_m"]} m')
        for part in support.get('with', []):
            if not isinstance(part, dict) or part.get('kind') not in ('primitive', 'furniture') or not part.get('name'):
                raise ValueError(f'L2 attached parts need kind and name: {part}')
        if set(support.get('with_instances', [])) - instances:
            raise ValueError('L2 with_instances must name task instances of the layout')
    l3 = spec.get('L3', {})
    if not isinstance(l3, dict) or set(l3) - {'robot'}:
        raise ValueError('L3 takes robot')
    if 'robot' in l3:
        _half_ranges(l3['robot'], limits['robot_xy_m'], limits['robot_yaw_deg'], 'L3 robot', L3_EXTRA_FIELDS)
        robot = l3['robot']
        if 'face_object' in robot and (robot['face_object'] not in instances or 'robot_start' not in layout):
            raise ValueError('L3 face_object must name a task instance of a layout with robot_start')
        distances = robot.get('min_object_distance_m', {})
        if (not isinstance(distances, dict) or set(distances) - instances
                or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in distances.values())):
            raise ValueError('L3 min_object_distance_m maps task instance names to non-negative metres')


def _stream(task_id, scene_id, seed, level, attempt=0):
    """Independent, versioned RNG stream per (task, scene, seed, level[, attempt])."""
    digest = hashlib.sha256(f'task_randomization/v1/{task_id}/{scene_id}/{seed}/{level}/{attempt}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def _endpoint(rng, half, band=0.):
    """One end of the axis (trial-only ``sample: endpoints``): low or high of an interval, -half or +half;
    with a band, uniformly within band of that end (``band_m``)."""
    low, high = (float(half[0]), float(half[1])) if isinstance(half, (list, tuple)) else (-float(half), float(half))
    if rng.random() < .5:
        return low + (float(rng.uniform(0., band)) if band > 0 else 0.)
    return high - (float(rng.uniform(0., band)) if band > 0 else 0.)


def _uniform(rng, half):
    if isinstance(half, (list, tuple)):  # an interval [low, high]; one draw, as a half-range
        low, high = float(half[0]), float(half[1])
        return float(rng.uniform(low, high)) if high > low else low
    return float(rng.uniform(-half, half)) if half > 0 else 0.


def _task_object_xy(scene, layout):
    points = {name: scene['household_prop_positions_m'][name][:2] for name in layout.get('household_props', {})}
    instances = {item['name'] for item in layout.get('add_instances', [])}
    points.update({item['name']: item['position_m'][:2] for item in scene.get('instances', []) if item['name'] in instances})
    return points


def resolve_task_episode(scene, task, *, seed, levels=()):
    """The scene with the task layout and the sampled levels applied; ``task_episode`` records the values."""
    levels = parse_levels(levels)
    if type(seed) is not int or seed < 0:
        raise ValueError('Episode seed must be a non-negative integer')
    layout = task.get('scene_layouts', {}).get(scene['id'])
    if layout is None:
        raise ValueError(f'Task {task["id"]} has no layout for scene {scene["id"]}')
    spec = layout.get('randomization', {})
    missing = [level for level in levels if level not in spec]
    if missing:
        raise ValueError(f'Task {task["id"]} defines no randomization for {missing}')
    values = {}
    base = deepcopy(layout)
    if 'L2' in levels:
        rng, moves = _stream(task['id'], scene['id'], seed, 'L2'), []
        for support in spec['L2']['supports']:
            dz = float(support['dz_m'][rng.integers(len(support['dz_m']))])
            moves.append(dict(kind=support['kind'], name=support['name'], dz_m=dz))
            for part in [support, *support.get('with', [])]:
                # Add to the layout's own offset of that part (b3/c4 already lower the island 10 cm).
                offsets = base.setdefault('position_offsets', [])
                entry = next((o for o in offsets if (o['kind'], o['name']) == (part['kind'], part['name'])), None)
                if entry is None:
                    offsets.append(dict(kind=part['kind'], name=part['name'], translation_m=[0., 0., dz]))
                else:
                    entry['translation_m'] = [*entry['translation_m'][:2], entry['translation_m'][2] + dz]
            for item in base.get('add_instances', []):
                if item['name'] in support.get('with_instances', []):
                    item['position_m'] = [*item['position_m'][:2], item['position_m'][2] + dz]
        values['L2'] = moves
    if 'L3' in levels:
        rng, ranges = _stream(task['id'], scene['id'], seed, 'L3'), spec['L3']['robot']
        if ranges.get('sample') == 'endpoints':  # trial only: the corners
            dx, dy = (_endpoint(rng, h, b) for h, b in zip(ranges.get('xy_m', [0., 0.]), ranges.get('band_m', [0., 0.])))
            dyaw = _endpoint(rng, ranges.get('yaw_deg', 0.))
        elif ranges.get('sample') == 'cut_boundary':  # trial only: uniformly on the corner cut's faces
            (hx, hy), hyaw, c = ranges['xy_m'], ranges['yaw_deg'], float(ranges['corner_cut']) - 2.
            r1, r2 = float(rng.random()), float(rng.random())
            if r1 + r2 > 1.:
                r1, r2 = 1. - r1, 1. - r2
            a, b, e = (1., 1., c), (1., c, 1.), (c, 1., 1.)  # the face's corners: sum c + 2
            q = [a[i] + r1 * (b[i] - a[i]) + r2 * (e[i] - a[i]) for i in range(3)]
            sx, sy, syaw = (1. if rng.random() < .5 else -1. for _ in range(3))
            dx, dy, dyaw = sx * q[0] * hx, sy * q[1] * hy, syaw * q[2] * hyaw
        else:
            while True:  # corner_cut: redraw a start whose three offsets are all near their ends
                dx, dy = (_uniform(rng, h) for h in ranges.get('xy_m', [0., 0.]))
                dyaw = _uniform(rng, ranges.get('yaw_deg', 0.))
                if 'corner_cut' not in ranges or sum(abs(v) / h for v, h in zip((dx, dy, dyaw), (*ranges['xy_m'], ranges['yaw_deg'])) if h) <= ranges['corner_cut']:
                    break
        if ranges.get('position_distribution') == 'forward_half_disk':  # A10: uniform over the half disk ahead
            radius = float(ranges['radius_m'])*math.sqrt(float(rng.random()))
            theta = float(rng.uniform(-math.pi/2, math.pi/2))
            yaw = math.radians(base['robot_start'].get('yaw_deg', 0.))
            dx = radius*math.cos(yaw+theta)
            dy = radius*math.sin(yaw+theta)
        if 'robot_start' in base:
            start = base['robot_start']
            base['robot_start'] = dict(start, position_xy_m=[start['position_xy_m'][0] + dx, start['position_xy_m'][1] + dy],
                                       yaw_deg=start.get('yaw_deg', 0.) + dyaw)
        values['L3'] = dict(dx_m=dx, dy_m=dy, dyaw_deg=dyaw)
    rejections, attempts = {}, 0
    for attempts in range(1, MAX_ATTEMPTS + 1):
        sample = deepcopy(base)
        if 'L1' in levels:
            rng, moved = _stream(task['id'], scene['id'], seed, 'L1', attempts - 1), {}
            for name, ranges in spec['L1']['objects'].items():
                if ranges.get('sample') == 'endpoints':
                    dx, dy = (_endpoint(rng, h, b) for h, b in zip(ranges.get('xy_m', [0., 0.]), ranges.get('band_m', [0., 0.])))
                else:
                    dx, dy = (_uniform(rng, h) for h in ranges.get('xy_m', [0., 0.]))
                dyaw = _uniform(rng, ranges.get('yaw_deg', 0.))
                moved[name] = dict(dx_m=dx, dy_m=dy, dyaw_deg=dyaw)
            for carrier, names in spec['L1'].get('carry', {}).items():  # riders: their own draw plus the carrier's
                for name in names:
                    own = moved.get(name, dict(dx_m=0., dy_m=0., dyaw_deg=0.))
                    moved[name] = dict(own, dx_m=own['dx_m'] + moved[carrier]['dx_m'], dy_m=own['dy_m'] + moved[carrier]['dy_m'],
                                       carried_by=carrier, own_dx_m=own['dx_m'], own_dy_m=own['dy_m'])
            for name, offset in moved.items():
                dx, dy, dyaw = offset['dx_m'], offset['dy_m'], offset['dyaw_deg']
                if name in sample.get('household_props', {}):
                    prop = sample['household_props'][name]
                    prop['position_xy_m'] = [prop['position_xy_m'][0] + dx, prop['position_xy_m'][1] + dy]
                    prop['yaw_deg'] = prop.get('yaw_deg', 0.) + dyaw
                for item in [*sample.get('add_instances', []), *sample.get('add_fixed_objects', [])]:
                    if item['name'] == name:
                        item['position_m'] = [item['position_m'][0] + dx, item['position_m'][1] + dy, item['position_m'][2]]
                        item['rotation_deg'] = [*item['rotation_deg'][:2], item['rotation_deg'][2] + dyaw]
            instances = {item['name']: item for item in sample.get('add_instances', [])}
            for name, ranges in spec['L1']['objects'].items():
                if not ranges.get('with_instances'):
                    continue
                move = moved[name]
                pivot = next(item['position_m'] for item in base['add_instances'] if item['name'] == name)
                c, s_ = math.cos(math.radians(move['dyaw_deg'])), math.sin(math.radians(move['dyaw_deg']))
                for child in ranges['with_instances']:
                    item = instances[child]
                    rx, ry = item['position_m'][0] - pivot[0], item['position_m'][1] - pivot[1]
                    item['position_m'] = [pivot[0] + move['dx_m'] + c*rx - s_*ry, pivot[1] + move['dy_m'] + s_*rx + c*ry,
                                          item['position_m'][2]]
                    item['rotation_deg'] = [*item['rotation_deg'][:2], item['rotation_deg'][2] + move['dyaw_deg']]
        robot_spec = spec.get('L3', {}).get('robot', {}) if 'L3' in levels else {}
        if robot_spec.get('min_object_distance_m') or robot_spec.get('face_object'):
            placed = {item['name']: item['position_m'][:2] for item in sample.get('add_instances', [])}
            start = sample['robot_start']['position_xy_m']
            close = [name for name, limit in sorted(robot_spec.get('min_object_distance_m', {}).items())
                     if math.dist(start, placed[name]) < limit]
            if close:
                reason = f'robot start closer than min_object_distance_m to {close[0]}'
                rejections[reason] = rejections.get(reason, 0) + 1
                continue
            if robot_spec.get('face_object'):
                target = placed[robot_spec['face_object']]
                facing = math.degrees(math.atan2(target[1] - start[1], target[0] - start[0]))
                sample['robot_start'] = dict(sample['robot_start'], yaw_deg=facing + values['L3']['dyaw_deg'])
                values['L3'] = dict(values['L3'], face_object=robot_spec['face_object'], facing_yaw_deg=facing,
                                    yaw_deg=facing + values['L3']['dyaw_deg'])
        try:
            result = apply_task_scene_layout(scene, dict(task, scene_layouts={**task['scene_layouts'], scene['id']: sample}))
        except ValueError as exc:
            reason = str(exc).split(':')[0]
            rejections[reason] = rejections.get(reason, 0) + 1
            continue
        if 'L1' in levels:
            points = _task_object_xy(result, sample)
            for name in spec['L1'].get('spacing_exempt', []):
                points.pop(name, None)
            names = sorted(points)
            crowded = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                       if math.dist(points[a], points[b]) < OBJECT_SPACING_M]
            if crowded:
                rejections['objects closer than the spacing limit'] = rejections.get('objects closer than the spacing limit', 0) + 1
                continue
            values['L1'] = moved
        break
    else:
        raise ValueError(f'No valid {levels} sample for task {task["id"]} seed {seed}: {rejections}')
    if 'L3' in levels and 'robot_start' not in layout:
        pose = deepcopy(result.get('robot_initial_pose') or {})
        if not pose.get('position'):
            raise ValueError('L3 needs a layout robot_start or a scene robot_initial_pose')
        moved = values['L3']
        pose['position'] = [pose['position'][0] + moved['dx_m'], pose['position'][1] + moved['dy_m'], pose['position'][2]]
        rotation = list(pose.get('rotation_deg', [0., 0., 0.]))
        pose['rotation_deg'] = [*rotation[:2], rotation[2] + moved['dyaw_deg']]
        result['robot_initial_pose'] = pose
    if 'L0' in levels:
        rng, l0 = _stream(task['id'], scene['id'], seed, 'L0'), spec['L0']
        textures = {}
        for name, choices in sorted(l0.get('textures', {}).items()):
            if sum(item['name'] == name for item in result['primitives']) != 1:
                raise ValueError(f'L0 texture target must be one scene primitive: {name}')
            textures[name] = str(choices[rng.integers(len(choices))])
        if textures:
            result['surface_texture_overrides'] = {**result.get('surface_texture_overrides', {}), **textures}
        chosen = {}
        for name, choices in sorted(l0.get('materials', {}).items()):
            primitives = [item for item in result['primitives'] if item['name'] == name]
            if len(primitives) != 1:
                raise ValueError(f'L0 material target must be one scene primitive: {name}')
            chosen[name] = primitives[0]['material'] = str(choices[rng.integers(len(choices))])
        scale = 1.
        if 'light_intensity_scale' in l0:
            scale = float(rng.uniform(*l0['light_intensity_scale']))
            result['light_intensity'] = result['light_intensity']*scale
        values['L0'] = dict(textures=textures, materials=chosen, light_intensity_scale=scale)
    result['task_episode'] = dict(schema_version=1, task_id=task['id'], scene_id=scene['id'], seed=seed,
                                  levels=list(levels), combination=combination_name(levels), values=values, attempts=attempts, rejections=rejections)
    return result


def main(argv=None):
    import sys
    from .project_catalog import load_household_task
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit('usage: python -m humanoid_newton.runtime.task_randomization <task> [size] [scene]')
    task = load_household_task(args[0])
    size = int(args[1]) if len(args) > 1 else 2
    scene_id = args[2] if len(args) > 2 else 'eai_room_fridge_001'
    combinations = level_combinations(task, scene_id, size)
    if not combinations:
        print(f'{args[0]}: no randomization levels defined for {scene_id}')
    for combination in combinations:
        print(f'{combination_name(combination):12s} --evaluation-task {args[0]} --task-seed <N> --task-levels {combination_name(combination)}')


if __name__ == '__main__':
    main()
