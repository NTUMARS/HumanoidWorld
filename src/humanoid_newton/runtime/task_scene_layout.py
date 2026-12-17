"""Task-owned object layouts on a shared scene; configuration only, no simulator imports.

A household task selects the objects it uses, following the RoboDojo and RoboTwin task
configuration: the scene keeps rooms, furniture and fixtures, and each task declares its
task-relevant objects, their placement on a named support and support-height offsets.
Objects authored for other tasks are absent unless the layout keeps them by name.

``task['scene_layouts'][scene_id]`` fields (metres, degrees):

- ``keep_instances``: scene ``instances`` names to retain (default: none).
- ``keep_visual_instances``: scene ``visual_instances`` (collision-free decorations such as
  plush toys) to retain (default: none).
- ``keep_articulated``: retain the scene's ``articulated`` object (default: false).
- ``articulated_floating``: load that object with a free root body instead of fixed to the world, so a robot can
  push or tip it (default: false; needs ``keep_articulated``).
- ``remove_furniture``: scene ``furniture`` names to drop, such as another task's cart.
- ``furniture_heightfields``: ``{furniture name: asset path}``; a static collision heightfield
  (built from that furniture's mesh) replaces its bounding box, so a prop can rest on a sofa seat.
- ``keep_household_accessories``: keep the static tray, bowl and book decor (default: true);
  false is only valid when the layout enables no household props.
- ``position_offsets``: entries for ``scene_offsets.offset_named_positions``; applied
  before placement, so props follow a moved support.
- ``household_props``: enabled rigid household props, each with ``support`` (a primitive
  name), ``position_xy_m`` and optional ``yaw_deg``. The prop rests on the support top.
- ``add_instances``: task-owned dynamic instances in the scene ``instances`` schema
  (``name``, ``asset_id``, ``position_m``, ``rotation_deg``, optional display ``adapter_usd``;
  ``loader`` ``rigid_usd``, the default, ``soft_volume`` for a registered free tetrahedral prop,
  or ``articulated_usd`` for a floating multi-body prop
  such as a cart on casters; optional ``mass_kg``, a positive measured mass over the package's,
  optional ``collision_approximation: "authored"`` on rigid or articulated USD: collide
  as the asset's authored ``physics:approximation``, such as a convex hull, instead of its triangle mesh); the
  asset origin is its bottom.
- ``add_garments``: task-owned hanging garments, simulated as one-way cloth (``engine/home_soft/garment.py``):
  ``name``, ``file`` (the garment's portable physics file, repository path), ``stand`` (the scene instance of the
  stand it hangs on; the garment takes that instance's pose), optional ``colliders`` (names of scene objects whose
  collision shapes the cloth meets, besides the robot, the stand's tubes and the floor) and the loader's settings.
- ``add_fixed_objects``: task-owned fixed props in the scene ``fixed_objects`` schema (``name``,
  ``asset_id``, ``loader`` ``rigid_usd`` or ``articulated_usd``, ``position_m``, ``rotation_deg``, optional
  ``adapter_usd``); an articulated one may give ``initial_joint_deg`` ``{joint name: degrees}``, such as a
  microwave door that starts open.
- ``fixed_object_joints``: ``{scene fixed object name: {joint name: degrees}}``, the initial joint coordinates of
  the scene's own articulated fixed objects in this task (their ``initial_joint_deg``), such as a door left ajar.
- ``fixed_object_initial_joint_deg``: initial joint coordinates for named fixed articulated objects (the scene's
  or the task's own; the A10 tasks' name for the same idea as ``fixed_object_joints``); merged into each object's
  initial state without changing the shared scene definition.
- ``add_collision_corrections``: invisible static boxes using the Gaussian scene correction schema.
- ``add_primitives``: task-owned static boxes in the scene ``primitives`` schema, for fixtures
  the shared scene lacks (an entry console, an exterior porch slab).
- ``add_collision_corrections``: task-owned invisible static boxes appended to a Gaussian scene's
  ``collision_corrections`` (engine/gaussian_scene.py schema: ``name``, ``position_m``, ``half_extents_m``,
  ``friction``, ``reason``), e.g. one flat slab flush with a scanned surface whose voxel collision is uneven where
  the task places an object on it (tray_carry's kitchen bar).
- ``add_furniture``: task-owned entries in the existing furniture schema. Native
  USD furniture uses ``collision: articulated`` and an explicit ``fixed_base``.
- ``furniture_collision_boxes``: measured static panel proxies in each retained
  furniture's normalized placement frame; allows a chair to enter under a table.
- ``background_fields``: ``{"background_field": field, "collision_field": field}`` (either or both): other
  files of the scene's background asset for its Gaussian visual and its floor collision, such as the eai room
  with the sofa moved (task b9).
- ``robot_start``: ``{"position_xy_m": [x, y], "yaw_deg": yaw}``; the robot's initial root pose
  (root height from the scene's ``robot_initial_pose``).
- ``lighting``: task-specific dome fill, area-light intensity scale, cone shaping flag
  and recorded revision. Applies to the shared scene's existing lights.
- ``randomization``: per-episode levels L0-L3, see ``task_randomization``.
"""
from copy import deepcopy
import math

from humanoid_newton.assets.household_props import CERAMIC_TUMBLER_HALF_EXTENTS_M

from .scene_offsets import offset_named_positions

LAYOUT_FIELDS = {'keep_instances', 'keep_visual_instances', 'keep_articulated', 'articulated_floating', 'remove_furniture',
                 'keep_household_accessories', 'furniture_heightfields', 'position_offsets', 'household_props', 'add_instances',
                 'add_fixed_objects', 'add_primitives', 'add_collision_corrections', 'add_furniture',
                 'furniture_collision_boxes', 'robot_start', 'randomization', 'background_fields', 'fixed_object_joints',
                 'lighting', 'fixed_object_initial_joint_deg', 'robot_initial_joints_deg', 'add_garments'}
INSTANCE_FIELDS = {'name', 'asset_id', 'loader', 'position_m', 'rotation_deg', 'adapter_usd', 'mass_kg',
                   'collision_approximation', 'scale'}
FIXED_OBJECT_FIELDS = INSTANCE_FIELDS - {'mass_kg'} | {'initial_joint_deg'}
PRIMITIVE_FIELDS = {'name', 'position_m', 'size_m', 'material', 'zone', 'collision', 'yaw_deg'}
# a hanging garment (engine/home_soft/garment.Garment): name, file, stand, and the loader's settings
GARMENT_FIELDS = {'name', 'file', 'stand', 'colliders', 'collider_skip', 'friction', 'iterations', 'floor_z_m', 'body_contact',
                  'wake_distance_m', 'pinch_opposition_deg', 'hold_checks', 'hold_closure', 'check_every', 'grip_pin', 'pin_rule',
                  'hand_depenetrate', 'relax_top_free', 'full_surface_contact', 'clamp_stall',
                  'surface_contact_shapes', 'surface_contact_iters'}
PROP_FIELDS = {'support', 'position_xy_m', 'yaw_deg'}
SUPPORT_MARGIN_M = .005
# Dynamic prop half extents about the body origin, as authored in assets/household_props.py (bottle
# 0.068 x 0.068 x 0.24 m). Kept here: that file carries an audited asset fingerprint (home_transfer).
PROP_HALF_EXTENTS_M = {'ceramic_tumbler_001': CERAMIC_TUMBLER_HALF_EXTENTS_M, 'water_bottle_001': (.034, .034, .12)}


def validate_garments(items):
    """Structural checks of ``add_garments`` (no scene, no files)."""
    if not isinstance(items, list):
        raise ValueError('add_garments must be a list')
    for item in items:
        if (not isinstance(item, dict) or set(item) - GARMENT_FIELDS or not {'name', 'file', 'stand'} <= set(item)
                or not all(isinstance(item[k], str) and item[k] for k in ('name', 'file', 'stand'))
                or not isinstance(item.get('colliders', []), list)):
            raise ValueError(f'A garment needs name, file and stand (the instance it hangs on), and only known fields: {item}')
    if len({item['name'] for item in items}) != len(items):
        raise ValueError('add_garments names must be unique')


def validate_initial_joints(item):
    """``initial_joint_deg`` of a prop: finite degrees per joint name, articulated USD props only."""
    joints = item.get('initial_joint_deg')
    if joints is None:
        return
    if (item.get('loader') != 'articulated_usd' or not isinstance(joints, dict) or not joints
            or any(not isinstance(name, str) or not name or type(value) not in (int, float) or not math.isfinite(value)
                   for name, value in joints.items())):
        raise ValueError(f'initial_joint_deg needs an articulated USD prop and finite degrees per joint: {item}')


def validate_task_scene_layout(layout):
    """Structural checks that need no scene; scene-dependent checks run when applied."""
    if not isinstance(layout, dict) or set(layout) - LAYOUT_FIELDS:
        raise ValueError(f'Unknown task scene layout fields: {sorted(set(layout) - LAYOUT_FIELDS)}')
    for field in ('keep_instances', 'keep_visual_instances', 'remove_furniture'):
        keep = layout.get(field, [])
        if not isinstance(keep, list) or len(set(keep)) != len(keep):
            raise ValueError(f'{field} must be a list of unique instance names')
    if type(layout.get('keep_articulated', False)) is not bool:
        raise ValueError('keep_articulated must be boolean')
    if type(layout.get('articulated_floating', False)) is not bool:
        raise ValueError('articulated_floating must be boolean')
    if layout.get('articulated_floating', False) and not layout.get('keep_articulated', False):
        raise ValueError('articulated_floating needs keep_articulated')
    if type(layout.get('keep_household_accessories', True)) is not bool:
        raise ValueError('keep_household_accessories must be boolean')
    if not layout.get('keep_household_accessories', True) and layout.get('household_props'):
        raise ValueError('Household props cannot be enabled without their accessories')
    if 'lighting' in layout:  # the standard lighting fields, plus the optional dome_lower
        lighting = layout['lighting']
        if (not isinstance(lighting, dict)
                or set(lighting) - {'dome_lower'} != {'revision', 'dome_intensity', 'area_intensity_scale', 'area_shaping'}
                or not isinstance(lighting['revision'], str) or not lighting['revision'].strip()
                or type(lighting['area_shaping']) is not bool
                or any(type(lighting[key]) not in (int, float) or not math.isfinite(lighting[key])
                       or lighting[key] <= 0 for key in ('dome_intensity', 'area_intensity_scale'))):
            raise ValueError('Task lighting needs a revision, positive dome and area intensity values, and an area shaping flag')
        # dome_lower: the dome's lower hemisphere as a share of its upper one (absent: a uniform dome). A uniform
        # dome also lights from below the floor (rendering/scene_lighting.dome_gradient_texture)
        if 'dome_lower' in lighting and not (type(lighting['dome_lower']) in (int, float) and 0. <= lighting['dome_lower'] <= 1.):
            raise ValueError('Task lighting dome_lower must be within [0, 1]')
    fields = layout.get('background_fields', {})
    if (not isinstance(fields, dict) or set(fields) - {'background_field', 'collision_field'}
            or not all(isinstance(v, str) and v for v in fields.values())):
        raise ValueError('background_fields maps background_field and/or collision_field to asset file fields')
    if not isinstance(layout.get('position_offsets', []), list):
        raise ValueError('position_offsets must be a list')
    initial = layout.get('fixed_object_initial_joint_deg', {})
    if not isinstance(initial, dict) or any(not isinstance(n, str) or not n for n in initial):
        raise ValueError('fixed_object_initial_joint_deg maps fixed object names to joint coordinates')
    for joints in initial.values():
        if joints is None:
            raise ValueError('Initial fixed-object joint coordinates must be a nonempty mapping')
        validate_initial_joints(dict(loader='articulated_usd', initial_joint_deg=joints))
    for item in layout.get('add_instances', []):
        if (not isinstance(item, dict) or set(item) - INSTANCE_FIELDS
                or not {'name', 'asset_id', 'position_m', 'rotation_deg'} <= set(item)
                or item.get('loader', 'rigid_usd') not in ('rigid_usd', 'articulated_usd', 'soft_volume')):
            raise ValueError('Task instances need name, asset_id, position_m, rotation_deg and a rigid_usd, '
                             f'articulated_usd or soft_volume loader: {item}')
        scale = item.get('scale', 1.)  # optional uniform scale about the asset origin (engine/scene_objects.py)
        if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
                or (scale != 1 and item.get('loader', 'rigid_usd') not in ('rigid_usd', 'articulated_usd'))):
            raise ValueError(f'Task instance scale must be a positive number on a rigid or articulated USD prop: {item}')
        mass = item.get('mass_kg', 1.)  # a measured prop mass over the package's
        if type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0:
            raise ValueError(f'Task instance mass_kg must be a positive number: {item}')
    if 'add_garments' in layout:
        validate_garments(layout['add_garments'])
    fixed = layout.get('add_fixed_objects', [])
    if not isinstance(fixed, list):
        raise ValueError('add_fixed_objects must be a list')
    for item in fixed:
        if (not isinstance(item, dict) or set(item) - FIXED_OBJECT_FIELDS
                or not {'name', 'asset_id', 'loader', 'position_m', 'rotation_deg'} <= set(item)
                or item['loader'] not in ('rigid_usd', 'articulated_usd')):
            raise ValueError(f'Task fixed objects need name, asset_id, a rigid or articulated USD loader, '
                             f'position_m and rotation_deg: {item}')
        validate_initial_joints(item)
    joints = layout.get('fixed_object_joints', {})
    if not isinstance(joints, dict) or not all(isinstance(name, str) and name for name in joints):
        raise ValueError('fixed_object_joints maps scene fixed object names to {joint name: degrees}')
    for name, values in joints.items():
        validate_initial_joints({'loader': 'articulated_usd', 'name': name, 'initial_joint_deg': values})
    from humanoid_newton.engine.gaussian_scene import validate_collision_corrections
    validate_collision_corrections(layout.get('add_collision_corrections', []))
    for item in layout.get('add_primitives', []):
        if (not isinstance(item, dict) or set(item) - PRIMITIVE_FIELDS
                or not PRIMITIVE_FIELDS - {'yaw_deg'} <= set(item)):
            raise ValueError(f'Task primitives need the scene primitive fields: {item}')
    furniture = layout.get('add_furniture', [])
    if not isinstance(furniture, list):
        raise ValueError('add_furniture must be a list')
    required = {'name', 'source_file', 'source_sha256', 'source_prim', 'position_m',
                'yaw_deg', 'scale', 'zone', 'collision', 'fixed_base'}
    for item in furniture:
        if (not isinstance(item, dict) or not required <= set(item)
                or item['collision'] != 'articulated' or type(item['fixed_base']) is not bool):
            raise ValueError('Task furniture requires native USD geometry and explicit fixed_base')
    start = layout.get('robot_start')
    if start is not None and (not isinstance(start, dict) or set(start) - {'position_xy_m', 'yaw_deg'}
                              or not isinstance(start.get('position_xy_m'), list) or len(start['position_xy_m']) != 2
                              or any(type(v) not in (int, float) or not math.isfinite(v)
                                     for v in [*start['position_xy_m'], start.get('yaw_deg', 0.)])):
        raise ValueError('robot_start needs finite position_xy_m [x, y] and optional yaw_deg')
    props = layout.get('household_props', {})
    if not isinstance(props, dict) or set(props) - PROP_HALF_EXTENTS_M.keys():
        raise ValueError('Unknown household prop in task scene layout')
    for name, spec in props.items():
        if not isinstance(spec, dict) or set(spec) - PROP_FIELDS or not {'support', 'position_xy_m'} <= set(spec):
            raise ValueError(f'Household prop placement needs support and position_xy_m: {name}')
        xy = spec['position_xy_m']
        yaw = spec.get('yaw_deg', 0.)
        if (not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in [*xy, yaw])):
            raise ValueError(f'Household prop placement requires finite coordinates: {name}')
    if 'randomization' in layout:
        from .task_randomization import validate_task_randomization
        validate_task_randomization(layout['randomization'], layout)


def apply_task_scene_layout(scene, task):
    """Return the scene with the task's layout applied, or an unchanged copy without one."""
    layout = task.get('scene_layouts', {}).get(scene['id'])
    result = deepcopy(scene)
    if layout is None:
        return result
    validate_task_scene_layout(layout)
    keep = layout.get('keep_instances', [])
    missing = set(keep) - {item['name'] for item in result.get('instances', [])}
    if missing:
        raise ValueError(f'Task layout keeps unknown scene instances: {sorted(missing)}')
    result['instances'] = [item for item in result.get('instances', []) if item['name'] in keep]
    keep_visual = layout.get('keep_visual_instances', [])
    missing = set(keep_visual) - {item['name'] for item in result.get('visual_instances', [])}
    if missing:
        raise ValueError(f'Task layout keeps unknown visual instances: {sorted(missing)}')
    result['visual_instances'] = [item for item in result.get('visual_instances', [])
                                  if item['name'] in keep_visual]
    result['instances'] += [{'loader': 'rigid_usd', **deepcopy(item)} for item in layout.get('add_instances', [])]
    if layout.get('add_garments'):
        result['garments'] = deepcopy(layout['add_garments'])
    joints = layout.get('fixed_object_joints', {})
    fixed_by_name = {item['name']: item for item in result.get('fixed_objects', [])}
    missing = set(joints) - set(fixed_by_name)
    if missing:
        raise ValueError(f'fixed_object_joints names unknown scene fixed objects: {sorted(missing)}')
    for name, values in joints.items():
        if fixed_by_name[name].get('loader') != 'articulated_usd':
            raise ValueError(f'fixed_object_joints needs an articulated USD fixed object: {name}')
        fixed_by_name[name]['initial_joint_deg'] = {**fixed_by_name[name].get('initial_joint_deg', {}),
                                                    **{k: float(v) for k, v in values.items()}}
    result['fixed_objects'] = [*result.get('fixed_objects', []), *deepcopy(layout.get('add_fixed_objects', []))]
    for name, joints in layout.get('fixed_object_initial_joint_deg', {}).items():
        matches = [item for item in result['fixed_objects'] if item['name'] == name]
        if len(matches) != 1 or matches[0].get('loader') != 'articulated_usd':
            raise ValueError(f'Initial joints require one named fixed articulated object: {name}')
        matches[0]['initial_joint_deg'] = {**matches[0].get('initial_joint_deg', {}), **deepcopy(joints)}
    result['primitives'] = [*result.get('primitives', []), *deepcopy(layout.get('add_primitives', []))]
    result['collision_corrections'] = [*result.get('collision_corrections', []),
                                       *deepcopy(layout.get('add_collision_corrections', []))]
    if not layout.get('keep_articulated', False):
        result.pop('articulated', None)
    elif layout.get('articulated_floating', False) and result.get('articulated'):
        result['articulated']['floating'] = True
    fields = layout.get('furniture_heightfields', {})
    unknown = set(fields) - {item['name'] for item in result.get('furniture', [])} if isinstance(fields, dict) else {'?'}
    if unknown:
        raise ValueError(f'Collision heightfields name unknown furniture: {sorted(unknown)}')
    for item in result.get('furniture', []):
        if item['name'] in fields:
            item['collision_heightfield'] = fields[item['name']]
    remove = layout.get('remove_furniture', [])
    missing = set(remove) - {item['name'] for item in result.get('furniture', [])}
    if missing:
        raise ValueError(f'Task layout removes unknown furniture: {sorted(missing)}')
    result['furniture'] = [item for item in result.get('furniture', []) if item['name'] not in remove]
    result['furniture'] += deepcopy(layout.get('add_furniture', []))
    proxies = layout.get('furniture_collision_boxes', {})
    if not isinstance(proxies, dict) or set(proxies) - {i['name'] for i in result['furniture']}:
        raise ValueError('Collision boxes name unknown furniture')
    for item in result['furniture']:
        if item['name'] in proxies:
            if item.get('collision') != 'static_aabb':
                raise ValueError('Panel proxies require static furniture')
            item.update(collision='static_boxes', collision_boxes=deepcopy(proxies[item['name']]))
    result.update(layout.get('background_fields', {}))
    if lighting := layout.get('lighting'):
        result['lighting_revision'] = lighting['revision']
        result['light_intensity'] = lighting['dome_intensity']
        if 'dome_lower' in lighting:
            result['dome_lower'] = float(lighting['dome_lower'])
        for light in result.get('area_lights', []):
            light['intensity'] *= lighting['area_intensity_scale']
            if not lighting['area_shaping']:
                light.pop('shaping', None)
    result = offset_named_positions(result, layout.get('position_offsets', []))
    props = layout.get('household_props', {})
    positions, yaws = {}, {}
    for name, spec in props.items():
        supports = [item for item in result.get('primitives', []) if item['name'] == spec['support']]
        if len(supports) != 1:
            raise ValueError(f'Household prop support must be one named primitive: {spec["support"]}')
        support = supports[0]
        centre, size = support['position_m'], support['size_m']
        half = PROP_HALF_EXTENTS_M[name]
        x, y = spec['position_xy_m']
        # A conservative axis-aligned footprint test (prop yaw ignored, support assumed unrotated).
        if (abs(x - centre[0]) + max(half[:2]) > size[0]/2 - SUPPORT_MARGIN_M
                or abs(y - centre[1]) + max(half[:2]) > size[1]/2 - SUPPORT_MARGIN_M):
            raise ValueError(f'Household prop does not rest within its support: {name}')
        positions[name] = [float(x), float(y), centre[2] + size[2]/2 + half[2]]
        yaws[name] = float(spec.get('yaw_deg', 0.))
    if props:
        result['household_props'] = True
    elif not layout.get('keep_household_accessories', True):
        result['household_props'] = False
    # Unselected dynamic props are excluded; the static island accessories stay with the scene.
    result['household_prop_exclude'] = sorted(PROP_HALF_EXTENTS_M.keys() - props.keys())
    result['household_prop_positions_m'] = positions
    result['household_prop_yaw_deg'] = yaws
    if 'robot_start' in layout:
        start = layout['robot_start']
        height = (scene.get('robot_initial_pose') or {}).get('position', [0., 0., .793])[2]
        result['robot_initial_pose'] = dict(position=[*map(float, start['position_xy_m']), height],
                                            rotation_deg=[0., 0., float(start.get('yaw_deg', 0.))])
        if 'ground_height_m' in (scene.get('robot_initial_pose') or {}):
            result['robot_initial_pose']['ground_height_m'] = scene['robot_initial_pose']['ground_height_m']
    if layout.get('robot_initial_joints_deg'):
        # Carry the A10 robot-state override into the resolved scene, where seed_sonic reads it. Absent: unchanged.
        result['robot_initial_joints_deg'] = deepcopy(layout['robot_initial_joints_deg'])
    result['task_scene_layout'] = dict(task_id=task['id'], scene_id=scene['id'])
    return result


def support_top_m(scene, name):
    """Top height of a named primitive support in an (already composed) scene."""
    supports = [item for item in scene.get('primitives', []) if item['name'] == name]
    if len(supports) != 1:
        raise ValueError(f'Expected one support primitive: {name}')
    return supports[0]['position_m'][2] + supports[0]['size_m'][2]/2
