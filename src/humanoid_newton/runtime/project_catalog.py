"""Data-only project task -> scene -> asset resolution; no GPU imports.

Project scenarios complement, rather than replace, the original five SIMPLE Gym
tasks. An unevaluated collection scenario is never registered as an RL benchmark.
"""
from pathlib import Path
import json
import math
import re

REPO_ROOT = Path(__file__).resolve().parents[3]


def _inside(root, relative):
    root = root.resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Path escapes catalog root: {relative}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read(path):
    def unique_mapping(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate configuration key {key!r}: {path}')
            result[key] = value
        return result

    if path.suffix.lower() in ('.yaml', '.yml'):
        import yaml

        class ConfigurationLoader(yaml.SafeLoader):
            pass

        def construct_mapping(loader, node):
            # Flatten merges first so ambiguous inherited overrides also fail.
            loader.flatten_mapping(node)
            return unique_mapping((loader.construct_object(key, deep=True),
                                   loader.construct_object(value, deep=True))
                                  for key, value in node.value)

        ConfigurationLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
        data = yaml.load(path.read_text(encoding='utf-8'), Loader=ConfigurationLoader)
    elif path.suffix.lower() == '.json':
        data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_mapping)
    else:
        raise ValueError(f'Unsupported configuration format: {path}')
    if not isinstance(data, dict):
        raise ValueError(f'Expected an object: {path}')
    return data


def asset_manifest(asset_id, repo_root=REPO_ROOT):
    """The registered manifest (asset.json) of ``asset_id``."""
    root = Path(repo_root).resolve()
    index = _read(root / 'assets/index.json')
    if index['schema_version'] != 1:
        raise ValueError('Unsupported asset index version')
    asset = _read(_inside(root / 'assets', index['assets'][asset_id]))
    if asset['id'] != asset_id:
        raise ValueError('Asset ID mismatch')
    return asset


def asset_file(asset_id, field, repo_root=REPO_ROOT):
    return _inside(Path(repo_root).resolve(), asset_manifest(asset_id, repo_root)['files'][field])


def _named(index, group, name, root):
    data = _read(_inside(root / 'configs', index[group][name]))
    if data['schema_version'] != 1 or data['id'] != name:
        raise ValueError(f'Invalid {group} identity: {name}')
    return data


def load_household_task(task_id, repo_root=REPO_ROOT):
    """Read an unbound task definition without allocating physics or a controller."""
    root = Path(repo_root).resolve()
    index = _read(root / 'configs/index.json')
    task = _named(index, 'tasks', task_id, root)
    if task.get('kind') != 'household_task':
        raise ValueError(f'Expected household task definition: {task_id}')
    # A atoms, B tasks and C tasks composed of B subtasks.
    if task.get('difficulty') not in ('A', 'B', 'C'):
        raise ValueError(f'Invalid task difficulty: {task_id}')
    composition = task.get('composition', {})
    if (not isinstance(composition, dict) or set(composition) - {'includes', 'subtask_of'}
            or any(not isinstance(v, list) or set(v) - index['tasks'].keys() or task_id in v for v in composition.values())):
        raise ValueError(f'Task composition must list other registered task IDs: {task_id}')
    if task.get('readiness') != 'definition_only' or task.get('executable') is not False:
        raise ValueError(f'Household task has no qualified executable adapter: {task_id}')
    if not isinstance(task.get('scene_bindings'), dict):
        raise ValueError(f'Household scene bindings must be a mapping: {task_id}')
    layouts = task.get('scene_layouts', {})
    if not isinstance(layouts, dict) or set(layouts) - index['scenes'].keys():
        raise ValueError(f'Household scene layouts must map registered scene IDs: {task_id}')
    from .task_scene_layout import validate_task_scene_layout
    for layout in layouts.values():
        validate_task_scene_layout(layout)
    roles = task.get('required_roles')
    if not isinstance(roles, dict) or not roles:
        raise ValueError(f'Nonempty task roles required: {task_id}')
    stages = task.get('stages')
    if not isinstance(stages, list) or not stages:
        raise ValueError(f'Nonempty ordered task stages required: {task_id}')
    seen = set()
    for stage in stages:
        if not stage.get('id') or stage['id'] in seen:
            raise ValueError(f'Duplicate or missing stage ID: {task_id}')
        seen.add(stage['id'])
        if (not stage.get('action') or not stage.get('roles')
                or not set(stage['roles']) <= roles.keys()
                or not stage.get('completion_conditions')):
            raise ValueError(f'Invalid task stage: {task_id}/{stage["id"]}')
    if not task.get('initial_conditions') or not task.get('final_conditions') or not task.get('pending'):
        raise ValueError(f'Task conditions and readiness gaps required: {task_id}')
    if task.get('evaluation', {}).get('success_evaluator') not in (None, 'household_v1'):
        raise ValueError(f'Unknown household evaluator: {task_id}')
    contract = _read(_inside(root / 'configs', index['task_contract']))
    if contract.get('schema_version') != 1 or contract.get('id') != task.get('execution_contract'):
        raise ValueError(f'Invalid household execution contract: {task_id}')
    task['resolved_execution_contract'] = contract
    if 'checker' in task:
        from .household_checker import validate_specification
        validate_specification(task['checker'], contract['checker_defaults'])
    return task


def placement_geometry_file(scene_id, repo_root=REPO_ROOT):
    """Resolve scene-owned placement calibration through its native binding."""
    root = Path(repo_root).resolve()
    index = _read(root / 'configs/index.json')
    binding = _read(_inside(root / 'configs', index['scene_bindings'][scene_id]))
    return _inside(root / 'configs', binding['placement_geometry'])


def controller_file_provenance(task, repo_root=REPO_ROOT):
    """Fingerprint actual controller entry files, not transitive asset payloads.

    Called once at evaluated session startup, never in the physics loop. Robot
    mesh/include dependencies are not covered by an MJCF entry-file checksum.
    """
    from .fixtures import sha256
    root = Path(repo_root).resolve()
    files = {field: asset_file(task['policy_asset'], field, root)
             for field in ('encoder', 'decoder', 'observations')}
    files['planner'] = asset_file(task['planner_asset'], 'planner', root)
    files['robot_mjcf_entry'] = asset_file(task['robot_asset'], task['robot_mjcf_field'], root)
    files['robot_joint_friction'] = asset_file(task['robot_asset'], 'motor_friction', root)
    files['controller_executable'] = _inside(root,
        'whole_body_controller/gear_sonic_deploy/target/release/g1_deploy_onnx_ref')
    result = {}
    for name, path in files.items():
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise RuntimeError(f'Controller file changed during fingerprinting: {name}')
        result[name] = dict(path=str(path.relative_to(root)), sha256=digest, size_bytes=after.st_size)
    return dict(scope='controller and robot entry files; not transitive asset dependencies', files=result)


def _vector(value, *, positive=False):
    if not isinstance(value, list) or len(value) != 3 or any(
            type(v) not in (int, float) or not math.isfinite(v) or (positive and v <= 0) for v in value):
        raise ValueError(f'Invalid three-dimensional vector: {value}')


def resolve_hand(task, hand=None):
    """Resolve the hand into a consistent physics, visual and DDS profile.

    The official INSPIRE RH56DFX hands are the only supported hand.
    """
    selected = hand if hand is not None else task.get('hand', 'inspire')
    if selected != 'inspire':
        raise ValueError(f'Unsupported hand: {selected}; the G1 uses the official INSPIRE hands only')
    # A profile may select a registered variant of the INSPIRE MJCF (e.g. inspire_controller_mjcf_sole_outline, the
    # sole-outline foot collision); the joints, controller and visuals are the same.
    field = task.get('robot_mjcf_field', 'inspire_controller_mjcf')
    if not field.startswith('inspire_controller_mjcf'):
        raise ValueError(f'Unsupported robot MJCF field for the INSPIRE hands: {field}')
    task.update(hand=selected, robot_mjcf_field=field,
        robot_config_field='inspire_controller_config',
        # The authored MJCF meshes are published with the shared G1 finish (mjcf_visuals).
        robot_visual_field=None)


def load_project_task(task_id, repo_root=REPO_ROOT, *, hand=None, scene_id=None):
    """Resolve a controller profile and its selected scene before allocating GPU state.

    TaskEnv supplies its task-owned scene explicitly so another profile's default
    room is never loaded or required during independent task startup.
    """
    root = Path(repo_root).resolve()
    index = _read(root / 'configs/index.json')
    if index['schema_version'] != 1:
        raise ValueError('Unsupported project catalog version')
    scenarios = 'collection_scenarios' if 'collection_scenarios' in index else 'tasks'
    if scenarios == 'collection_scenarios' and task_id in index['tasks']:
        raise ValueError(f'Task {task_id} is definition-only: scene bindings and native evaluation are not implemented')
    if task_id not in index[scenarios]:
        available = ', '.join(sorted(index[scenarios]))
        raise ValueError(f'Unknown collection scenario {task_id!r}; available scenarios: {available}')
    task = _named(index, scenarios, task_id, root)
    resolve_hand(task, hand)
    if scene_id is not None:
        task['scene_id'] = scene_id
    scene = _named(index, 'scenes', task['scene_id'], root)
    if scene.get('robot_initial_pose') is not None:
        from humanoid_newton.engine.initial_pose import validate_initial_pose
        validate_initial_pose(scene['robot_initial_pose'])
    from humanoid_newton.rendering.scene_lighting import (
        validate_area_lights, validate_distant_lights, validate_shadow_catcher)
    validate_area_lights(scene.get('area_lights', []))
    validate_distant_lights(scene.get('distant_lights', []))
    validate_shadow_catcher(scene.get('shadow_catcher'))
    if task.get('control_clock', 'simulation') not in ('simulation', 'wall'):
        raise ValueError('control_clock must be simulation or wall')
    if task['controller'] != 'sonic' or scene['compiler'] != 'gaussian_floor_v1':
        raise ValueError('Unsupported controller or scene compiler')
    if task['objective']['kind'] != 'manual_collection' or task['objective']['success_evaluator'] is not None:
        raise ValueError('No success evaluator is implemented for this scenario')
    physics = task['physics']
    collision_profile = physics.get('robot_collision_profile')
    if collision_profile is not None:
        profiles = asset_manifest(task['robot_asset'], root).get('newton_collision_profiles', {})
        if not isinstance(collision_profile, str) or collision_profile not in profiles:
            raise ValueError(f'Unknown registered robot collision profile: {collision_profile}')
        settings = dict(profiles[collision_profile])
        if (type(settings.get('max_vertices')) is not int or settings['max_vertices'] < 4
                or not isinstance(settings.get('body_pattern'), str) or not settings['body_pattern']):
            raise ValueError(f'Invalid registered robot collision profile: {collision_profile}')
        re.compile(settings['body_pattern'])
        physics['robot_collision_profile_resolved'] = settings
    if physics['dt_s'] != .005 or type(physics['num_substeps']) is not int or physics['num_substeps'] < 1:
        raise ValueError('SONIC scenario requires a 5 ms tick and positive integer substeps')
    if type(physics['cuda_graph']) is not bool:
        raise ValueError('cuda_graph must be boolean')
    for flag, default in (('use_mujoco_contacts', False), ('enable_multiccd', False)):
        if type(physics.get(flag, default)) is not bool:
            raise ValueError(f'{flag} must be boolean')
    for capacity in ('nconmax', 'njmax'):
        if capacity in physics and (type(physics[capacity]) is not int or physics[capacity] < 1):
            raise ValueError(f'{capacity} must be a positive integer')
    from humanoid_newton.engine.actuator_execution import resolve_actuator_execution
    from humanoid_newton.teleop.sonic_agent_process import motor_gain_scale_arguments
    resolve_actuator_execution(physics.get('actuator_execution'))
    # SONIC launches with its policy's registered deployment tuning, as the robot does; a task or run sets
    # sonic_motor_gain_scales (None: no flags) only to launch it otherwise.
    task.setdefault('sonic_motor_gain_scales', asset_manifest(task['policy_asset'], root).get('motor_gain_scales'))
    motor_gain_scale_arguments(task['sonic_motor_gain_scales'])
    _vector(task['third_camera_offset_m'])
    _vector(task.get('robot_spawn_translation_m', [0., 0., 0.]))
    asset_file(task['robot_asset'], task['robot_mjcf_field'], root)
    asset_file(task['robot_asset'], task['robot_config_field'], root)
    if 'cameras' in task:
        camera = task['cameras']
        if camera.get('left_view', 'third_person') not in ('third_person', 'chest'):
            raise ValueError('left_view must be third_person or chest')
        if (camera['renderer'] not in ('ovrtx', 'newton_warp', 'opengl') or camera['head_profile'] != 'd455_nominal_rgb'
                or (camera['width'], camera['height']) not in ((640, 400), (1280, 800))
                or type(camera['fps']) not in (int, float) or not math.isfinite(camera['fps'])
                or not 1 <= camera['fps'] <= 60):
            raise ValueError('Unsupported camera profile/resolution or invalid FPS')
        if task['robot_visual_field'] is not None:
            asset_file(task['robot_asset'], task['robot_visual_field'], root)
        for field in ('encoder', 'decoder', 'observations'):
            asset_file(task['policy_asset'], field, root)
        asset_file(task['planner_asset'], 'planner', root)
    asset_file(scene['background_asset'], scene['background_field'], root)
    from .scene_initialization import validate_randomization
    validate_scene_instances(scene, root)
    validate_randomization(scene)
    from humanoid_newton.engine.gaussian_scene import validate_gaussian_scene
    validate_gaussian_scene(scene, root)
    return task, scene


def build_project_scene(builder, definition, root='/World/envs/env_0'):
    """Dispatch an explicit compiler; new asset instances need no new script."""
    if definition['compiler'] != 'gaussian_floor_v1':
        raise ValueError(f"Unknown scene compiler: {definition['compiler']}")
    from humanoid_newton.engine.gaussian_scene import add_gaussian_scene
    return add_gaussian_scene(builder, definition, root)


def asset_metadata(asset_id: str, repo_root=REPO_ROOT) -> dict:
    """Read a registered asset manifest without loading simulation packages."""
    root = Path(repo_root).resolve()
    index = _read(root / 'assets/index.json')
    if index['schema_version'] != 1:
        raise ValueError('Unsupported asset index version')
    asset = _read(_inside(root / 'assets', index['assets'][asset_id]))
    if asset['id'] != asset_id:
        raise ValueError('Asset ID mismatch')
    return asset


def validate_scene_instances(scene: dict, root=REPO_ROOT) -> None:
    """Validate independent prop assets for every supported scene compiler."""
    for item in scene.get('instances', []):
        if item.get('loader') not in ('rigid_usd', 'articulated_usd', 'compliant_paper_mjcf', 'soft_surface', 'soft_volume'):
            raise ValueError('Independent dynamic props require a supported USD/paper loader')
    for item in scene.get('fixed_objects', []):
        if item.get('loader') not in ('rigid_usd', 'articulated_usd'):
            raise ValueError('Independent fixed props require a rigid or articulated USD loader')
    names = set()
    for item in [*scene.get('instances', []), *scene.get('fixed_objects', []), *([scene['articulated']] if scene.get('articulated') else [])]:
        name = item['name']
        if not re.fullmatch('[a-z][a-z0-9_]*', name) or name in names:
            raise ValueError(f'Invalid or duplicate instance name: {name}')
        names.add(name)
        _vector(item['position_m'])
        _vector(item['rotation_deg'])
        loader = item.get('loader', 'articulated_mjcf')
        if loader not in ('rigid_usd', 'articulated_usd', 'compliant_paper_mjcf', 'soft_surface', 'soft_volume', 'articulated_mjcf'):
            raise ValueError(f'Unsupported loader: {loader}')
        from .task_scene_layout import validate_initial_joints
        validate_initial_joints(item)
        asset_file(item['asset_id'], 'physics_mjcf' if loader in ('compliant_paper_mjcf', 'articulated_mjcf') else 'newton_usd', root)
        if loader == 'soft_surface':
            asset_file(item['asset_id'], 'deformable_surface', root)
        if loader == 'soft_volume':
            for field in ('deformable_volume', 'deformable_visual', 'physics_parameters'):
                asset_file(item['asset_id'], field, root)
        if loader == 'compliant_paper_mjcf':
            asset_file(item['asset_id'], 'newton_usd', root)
        if loader == 'articulated_mjcf':
            asset_file(item['visual_asset'], item['visual_field'], root)
