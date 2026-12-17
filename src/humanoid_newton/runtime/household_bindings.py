"""Resolve registered household bindings using the composed episode scene.

Reuse exact scene and INSPIRE native resolvers. Geometry is registered data;
missing grasp calibration is retained as a gap, never inferred from contact.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import math

import numpy as np

from .physics_bindings import PhysicsBindings
from .project_catalog import REPO_ROOT, _inside, _read
from .robot_task_bindings import bind_inspire_task_roles, resolve_inspire_body_paths
from .scene_role_bindings import bind_scene_roles


def prepare_task_binding(task_id, scene_id, binding_path=None, *, scene=None, repo_root=REPO_ROOT):
    """Load physical roles independently of checker availability or robot skills."""
    from .project_catalog import load_household_task
    task = load_household_task(task_id, repo_root)
    if binding_path is not None:
        path = Path(binding_path)
        binding = _read(path if path.is_absolute() else Path(repo_root)/path)
    elif scene_id in task.get('scene_bindings', {}):
        binding = _read(_inside(Path(repo_root)/'configs', task['scene_bindings'][scene_id]))
    else:
        return {}
    if binding.get('task_id', task_id) != task_id or binding.get('scene_id') != scene_id:
        raise ValueError('Household binding/task/scene identity mismatch')
    if 'task_roles' in binding:
        bound, missing = binding['task_roles'], binding.get('missing_roles', {})
        if set(bound) & set(missing) or set(bound) | set(missing) != set(task['required_roles']):
            raise ValueError('Every required task role must be bound or explicitly missing')
        if any(not isinstance(reason, str) or not reason for reason in missing.values()):
            raise ValueError('Missing physical roles require explicit reasons')
        if binding.get('binding_coverage') != ('partial' if missing else 'all_roles_bound'):
            raise ValueError('Physical binding coverage contradicts missing roles')
        for name, references in bound.items():
            if not isinstance(references, list) or not references:
                raise ValueError('Task role requires physical references: '+name)
            for reference in references:
                group, _, key = reference.partition('/')
                if group not in ('objects', 'regions', 'fixtures', 'native_roles') or key not in binding.get(group, {}):
                    raise ValueError('Unknown task role reference: '+reference)
    if binding.get('resolution'):
        if scene is None:
            from .task_scene_layout import apply_task_scene_layout
            index = _read(Path(repo_root)/'configs/index.json')
            scene = apply_task_scene_layout(_read(_inside(Path(repo_root)/'configs', index['scenes'][scene_id])), task)
        binding = resolve_binding_scene(binding, scene, repo_root=repo_root)
    return binding


def _path(root, relative):
    if (not isinstance(relative, str) or not relative or relative.startswith('/')
            or any(part in ('', '.', '..') for part in relative.split('/'))):
        raise ValueError('Invalid environment-relative native path: '+repr(relative))
    if not root.startswith('/') or root.endswith('/'):
        raise ValueError('Explicit absolute environment root required')
    return root+'/'+relative


def resolve_binding_scene(binding, scene, *, repo_root=REPO_ROOT):
    """Resolve geometry before simulation, including L1/L2 episode placements."""
    result = deepcopy(binding)
    if not result:
        return result
    if result['scene_id'] != scene['id']:
        raise ValueError('Household binding/scene identity mismatch')
    options = result.get('resolution', {})
    root = options.get('environment_root', '/World/envs/env_0')
    for group, entries in options.get('scene_constraints', {}).items():
        if group not in ('instances', 'furniture', 'articulated'):
            raise ValueError('Unsupported binding scene constraint: '+group)
        items = ([scene['articulated']] if scene.get('articulated') else []) if group == 'articulated' else scene.get(group, [])
        for name, expected in entries.items():
            matches = [item for item in items if item['name'] == name]
            if len(matches) != 1 or any(matches[0].get(key) != value for key, value in expected.items()):
                raise ValueError('Bound scene geometry changed: '+name)
    if options.get('environment_relative'):
        for entries in (result.get('objects', {}), result.get('regions', {}),
                        result.get('fixtures', {}), result.get('native_roles', {})):
            for entry in entries.values():
                for key in ('body', 'joint', 'pedal_joint'):
                    if key in entry:
                        entry[key] = _path(root, entry[key])
                for key in ('shapes', 'support_shapes', 'pedal_shapes'):
                    if key in entry:
                        entry[key] = [_path(root, path) for path in entry[key]]
        options['environment_relative'] = False
    catalog_path = options.pop('geometry_catalog', None)
    if catalog_path:
        catalog = _read(_inside(Path(repo_root)/'configs', catalog_path))
        if catalog.get('schema_version') != 1:
            raise ValueError('Unsupported binding geometry catalog')
        for oid, obj in result.get('objects', {}).items():
            profile = deepcopy(catalog['objects'][obj.pop('geometry_profile')])
            profile.pop('provenance', None)
            obj.update(profile)
    # Fingerprints pin the actual geometry used by the copied extent/interior data.
    for source in result.get('geometry_sources', []):
        path = _inside(Path(repo_root), source['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Household binding geometry is stale: '+source['path'])
    for name, reference in options.get('region_sources', {}).items():
        region = result['regions'][name]
        items = scene['primitives' if reference['kind'] == 'primitive' else 'furniture']
        matches = [item for item in items if item['name'] == reference['name']]
        if len(matches) != 1:
            raise ValueError('Bound support absent from composed scene: '+reference['name'])
        item = matches[0]
        if reference['kind'] == 'primitive':
            if item['collision'] is not True:
                raise ValueError('Bound primitive has no physical support: '+item['name'])
            half = np.asarray(item['size_m'], float)/2
            region['position_m'] = [*item['position_m'][:2], item['position_m'][2]+half[2]]
            angle = math.radians(item.get('yaw_deg', 0.))/2
            region['quaternion_xyzw'] = [0., 0., math.sin(angle), math.cos(angle)]
            margin = reference.get('margin_m', 0.)
            region['lower_m'] = [-half[0]+margin, -half[1]+margin, reference.get('lower_z_m', -.01)]
            region['upper_m'] = [half[0]-margin, half[1]-margin, reference['height_m']]
        elif reference['kind'] == 'furniture':
            # The current furniture compiler uses world AABBs. Translation may
            # vary per episode; changed rotation/scale requires new calibration.
            identity = ('source_file', 'source_sha256', 'source_prim', 'yaw_deg', 'scale', 'scale_xyz',
                        'height_scale', 'collision', 'collision_boxes', 'collision_overrides', 'fixed_base', 'lock_internal_joints')
            if any(item.get(key) != reference['reference'].get(key) for key in identity):
                raise ValueError('Bound furniture geometry changed: '+item['name'])
            delta = np.asarray(item['position_m'])-reference['reference']['position_m']
            region['position_m'] = (np.asarray(reference['position_m'])+delta).tolist()
        else:
            raise ValueError('Unsupported household support source: '+reference['kind'])
    return result


def resolve_native_binding(binding, snapshot):
    """Compile exact object/fixture/robot identities and freeze the manifest."""
    result = deepcopy(binding)
    options = result.get('resolution', {})
    if not options:
        return result  # Historical frozen bindings keep their original contract.
    if options.get('environment_relative') or 'geometry_catalog' in options:
        raise ValueError('Resolve household scene geometry before native identities')
    roles = {}
    def native_shapes(name, obj):
        if obj.pop('body_shapes', False):
            root = options.get('environment_root', '/World/envs/env_0')
            prefix = root+'/'
            if not obj['body'].startswith(prefix):
                raise ValueError('Object belongs to another environment')
            resolved = bind_scene_roles(snapshot, {name: dict(body=obj['body'][len(prefix):], body_shapes=True)}, root)
            obj['shapes'] = resolved.roles[name]['shapes']
    for oid, obj in result.get('objects', {}).items():
        native_shapes(oid, obj)
        roles['object/'+oid] = {key: obj[key] for key in ('body', 'shapes') if key in obj}
    for oid, entry in result.get('native_roles', {}).items():
        native_shapes(oid, entry)
        roles['task/'+oid] = {key: entry[key] for key in ('body', 'shapes', 'joint') if key in entry}
    for name, region in result.get('regions', {}).items():
        entry = {key: region[key] for key in ('body',) if key in region}
        if 'support_shapes' in region:
            entry['shapes'] = region['support_shapes']
        if entry:
            roles['region/'+name] = entry
    for name, fixture in result.get('fixtures', {}).items():
        roles['fixture/'+name] = dict(joint=fixture['joint'])
        if 'pedal_joint' in fixture:
            roles['pedal/'+name] = dict(joint=fixture['pedal_joint'], shapes=fixture['pedal_shapes'])
    robot_root = options.get('robot_root')
    if robot_root:
        paths = resolve_inspire_body_paths(snapshot,
            _path(options.get('environment_root', '/World/envs/env_0'), robot_root),
            include_feet=options.get('include_feet', False))
        native, _, _ = bind_inspire_task_roles(snapshot, paths, existing_roles=roles)
        roles = native.roles
        result['robot'] = dict(body=roles['robot']['body'])
        hands = result.setdefault('hands', {})
        for side in ('left', 'right'):
            hand = hands.setdefault(side, {})
            hand.update(body=roles[side+'_wrist']['body'], shapes=roles[side+'_hand']['shapes'],
                thumb_shapes=roles[side+'_thumb']['shapes'], finger_shapes=roles[side+'_fingers']['shapes'])
        if options.get('include_feet'):
            result['feet_shapes'] = roles['left_foot']['shapes']+roles['right_foot']['shapes']
    else:
        roles['robot'] = dict(body=result['robot']['body'])
    result['native_manifest'] = PhysicsBindings(snapshot, roles).manifest()
    return result
