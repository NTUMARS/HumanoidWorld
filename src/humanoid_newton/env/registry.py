"""Task registry (benchmark v2): task id -> YAML configuration, module and class.

RoboDojo rule: the task id is the YAML file stem, the module name and the class name. Task ``<id>`` is
``configs/tasks/<id>.yaml`` (``schema_version: 2``), the module ``humanoid_newton.tasks.<id>`` and the class
``<id>`` in it, a ``TaskEnv`` subclass. ``configs/tasks/_template.yaml`` documents every field; files whose stem
starts with ``_`` are not tasks. Legacy ``configs/tasks/*.json`` definitions (the eai prototype tasks b3, b9, b12,
b13 and the archived household tasks) are not v2 tasks and are ignored here.

Everything in this module is configuration only (no simulator imports, no GPU). ``load_task`` imports the task
module and instantiates its class; a task does no GPU work before ``setup()``. ``check_task`` adds the
scene-dependent checks that ``bash scripts/hb.sh check <task>`` prints: registered scene, scene payload present,
task layout applies, randomization resolves, task class found.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import keyword
import math
from pathlib import Path
import re
from typing import NamedTuple

from humanoid_newton.runtime.project_catalog import REPO_ROOT, _inside, _read

SCHEMA_VERSION = 2
TASK_CONFIG_DIR = REPO_ROOT / 'configs/tasks'
# kosmo_home_crossroom_001: Kosmo v1 home_1 with the latched bathroom door (task c6).
# c5 runs in Roomtour; hws_*: the ten A10 cross-scene settings (category E).
# office_break_bar_001: task B17 tray_carry_bar.
# factory_equipment_room_001: task A5 box_to_trolley_v2_factory.
# sharpa90_laundry_075: Sharpa-90 scanned scene 075, the public laundry room (task a4; the room's display is built
# from HF humanoid-benchmark/task-scenes scenes_clean/075, evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py).
ACTIVE_SCENES = ('eai_room_001', 'eai_room_fridge_001', 'kosmo_home_crossroom_001', 'roomtour',
                 'hws_002', 'hws_004', 'hws_019', 'hws_022', 'hws_027',
                 'hws_028', 'hws_042', 'hws_053', 'hws_062', 'hws_074', 'office_break_bar_001',
                 'factory_equipment_room_001',
                 'task_scan_081', 'kosmo_10_080', 'kosmo_08_086', 'kosmo_07_082', 'kosmo_05_089',
                 'kosmo_02_multi_room',
                 # kosmo_assets rooms of the box_to_trolley_v2_factory cross-scene evaluation (evaluation/a5_box_trolley/e_rooms.json)
                 'kosmo_024_material_showroom', 'kosmo_029_reception', 'kosmo_040_sofa_showroom', 'kosmo_044_barbershop',
                 'kosmo_051_screening_hall', 'kosmo_080_residence', 'kosmo_085_residence',
                 'hws_079_a8', 'hws_079',
                 # kosmo_assets rooms of the A10 trolley_push cross-scene evaluation (configs/evaluation/a10_cross_scene_kosmo.json)
                 'kosmo_a10_002', 'kosmo_a10_008', 'kosmo_a10_029', 'kosmo_a10_051',
                 # A2 / A26 / A11
                 'a26_room008', 'a26_kosmo_home_v2', 'a26_kosmo_office003_v2', 'task_scan_040')
ACTIVE_SCENES += tuple(f'a26_kosmo_e{i:02d}_switchonly_v3' for i in range(10))
ACTIVE_SCENES += tuple(f'a2_kosmo_{i:02d}' for i in (2,7,9,10,12,13,16,17,21,24))
ACTIVE_SCENES += ('sharpa90_laundry_075',)
REQUIRED_FIELDS = ('schema_version', 'id', 'instruction', 'scene')
OPTIONAL_FIELDS = ('layout', 'randomization', 'success', 'expert', 'episode', 'qa', 'physics_profile', 'camera_look', 'contacts')
CAMERA_LOOKS = ('auto_exposure',)  # rendering/robot_cameras.py: a task's robot-view look instead of the mounts' LUT
# Task-level collection gates read by collect/loop.py and collect/qa.py; the collect profile holds the defaults.
QA_FIELDS = ('movable_objects', 'min_pelvis_z_m')
# SONIC's mode-1 planner stands still below 0.2 m/s, so walks and pushes stall.
SONIC_MIN_SPEED_MPS = .2
STANDING_PELVIS_Z_M = .785  # measured standing pelvis height under SONIC
# Keys with these unit suffixes hold a finite number or a list of finite numbers.
UNIT_SUFFIXES = ('_m', '_s', '_deg', '_rad', '_mps', '_kg')
_ID = re.compile(r'[a-z][a-z0-9_]*')
_LFS_POINTER = b'version https://git-lfs.github.com/spec/'


class TaskConfigError(ValueError):
    """A v2 task configuration that cannot be used; the message names the file and the field."""


class Check(NamedTuple):
    """One line of ``check_task`` or ``hb doctor``: status is ok, warn, fail or skip."""
    name: str
    status: str
    detail: str


def _relative(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _read_yaml(path: Path) -> dict:
    """Strict YAML (duplicate keys fail, top level must be a mapping), errors naming the file."""
    import yaml
    try:
        return _read(path)
    except (ValueError, yaml.YAMLError) as exc:
        raise TaskConfigError(f'{_relative(path)}: {exc}') from exc


def check_task_id(task_id) -> str:
    """A task id is a snake_case Python identifier: it is also a module and a class name."""
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id) or keyword.iskeyword(task_id):
        raise TaskConfigError(f'Invalid task id {task_id!r}: use snake_case ([a-z][a-z0-9_]*), not a Python keyword')
    return task_id


def list_tasks(config_dir: Path | None = None) -> list[str]:
    """Sorted ids of the v2 tasks: ``configs/tasks/*.yaml`` declaring ``schema_version: 2``.

    A YAML file that does not parse is an error (it would hide a task); other schema versions are skipped, and so are
    the A3 / A7 suite configurations (``initial_scene``: layered on the shared initial scene by
    evaluation/task_suites/task_config.py, not registry tasks).
    """
    directory = Path(config_dir) if config_dir is not None else TASK_CONFIG_DIR
    tasks = []
    for path in sorted(directory.glob('*.yaml')):
        if path.stem.startswith('_'):
            continue
        data = _read_yaml(path)
        if data.get('schema_version') == SCHEMA_VERSION and 'initial_scene' not in data:
            tasks.append(path.stem)
    return tasks


def task_config_path(task_id: str, config_dir: Path | None = None) -> Path:
    directory = Path(config_dir) if config_dir is not None else TASK_CONFIG_DIR
    path = directory / f'{check_task_id(task_id)}.yaml'
    if path.is_file():
        return path
    legacy = directory / f'{task_id}.json'
    hint = f'; {_relative(legacy)} is a legacy prototype task, not a v2 task' if legacy.is_file() else ''
    try:
        available = ', '.join(list_tasks(directory)) or 'none'
    except TaskConfigError as exc:
        available = f'unknown ({exc})'
    raise TaskConfigError(f'Unknown task {task_id!r}: no {_relative(path)}{hint}; v2 tasks: {available}')


def registered_scenes() -> dict:
    """Scene id -> configuration path from ``configs/index.json``."""
    try:
        return _read(REPO_ROOT / 'configs/index.json')['scenes']
    except (OSError, KeyError, ValueError) as exc:
        raise TaskConfigError(f'configs/index.json has no readable scenes mapping: {type(exc).__name__}: {exc}') from exc


def load_scene_config(scene_id: str) -> dict:
    """A registered scene definition (``configs/scenes/<id>.json``), unchanged; configuration only."""
    scenes = registered_scenes()
    if scene_id not in scenes:
        raise TaskConfigError(f'Scene {scene_id!r} is not registered in configs/index.json')
    scene = _read(_inside(REPO_ROOT / 'configs', scenes[scene_id]))
    if scene.get('schema_version') != 1 or scene.get('id') != scene_id:
        raise TaskConfigError(f'configs/{scenes[scene_id]}: expected schema_version 1 and id {scene_id!r}')
    return scene


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_values(value, field: str, where: str) -> None:
    """No NaN/inf anywhere; unit-suffixed keys hold numbers or lists of numbers."""
    if isinstance(value, float) and not math.isfinite(value):
        raise TaskConfigError(f'{where}: {field} must be finite, got {value}')
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TaskConfigError(f'{where}: {field} keys must be strings, got {key!r}')
            name = f'{field}.{key}'
            if key.endswith(UNIT_SUFFIXES) and not (
                    _is_number(item) or isinstance(item, list) and item and all(_is_number(v) for v in item)):
                raise TaskConfigError(f'{where}: {name} must be a finite number or a list of finite numbers, '
                                      f'got {item!r}')
            _check_values(item, name, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_values(item, f'{field}[{index}]', where)


def validate_task_config(config: dict, task_id: str, *, source: str | None = None) -> list[str]:
    """Raise ``TaskConfigError`` for an invalid schema 2 task; return notices that do not block it.

    Layout fields are those of ``runtime/task_scene_layout.py`` and randomization levels, ranges and limits those
    of ``runtime/task_randomization.py``; both are validated by those modules. Scene-dependent checks (named
    objects exist, assets present) are in ``check_task``.
    """
    where = source or f'task {task_id}'
    check_task_id(task_id)
    if not isinstance(config, dict):
        raise TaskConfigError(f'{where}: expected a mapping')
    unknown = sorted(set(config) - {*REQUIRED_FIELDS, *OPTIONAL_FIELDS})
    if unknown:
        raise TaskConfigError(f'{where}: unknown top-level fields {unknown}; '
                              f'allowed: {[*REQUIRED_FIELDS, *OPTIONAL_FIELDS]}')
    missing = [field for field in REQUIRED_FIELDS if field not in config]
    if missing:
        raise TaskConfigError(f'{where}: missing required fields {missing}')
    if type(config['schema_version']) is not int or config['schema_version'] != SCHEMA_VERSION:
        raise TaskConfigError(f'{where}: schema_version must be {SCHEMA_VERSION}, got {config["schema_version"]!r}')
    if config['id'] != task_id:
        raise TaskConfigError(f'{where}: id {config["id"]!r} must equal the file stem {task_id!r} '
                              '(task id == file stem == module == class)')
    if not isinstance(config['instruction'], str) or not config['instruction'].strip():
        raise TaskConfigError(f'{where}: instruction must be a non-empty string')
    scene = config['scene']
    if scene not in ACTIVE_SCENES:
        raise TaskConfigError(f'{where}: scene {scene!r} is not an active scene {list(ACTIVE_SCENES)}')
    if scene not in registered_scenes():
        raise TaskConfigError(f'{where}: scene {scene!r} is not registered in configs/index.json')
    for field in OPTIONAL_FIELDS:
        if field == 'camera_look':
            if field in config and config[field] not in CAMERA_LOOKS:
                raise TaskConfigError(f'{where}: camera_look must be one of {list(CAMERA_LOOKS)}, got {config[field]!r}')
            continue
        if field == 'physics_profile':  # a registered collection scenario id (configs/index.json)
            if field in config and not isinstance(config[field], str):
                raise TaskConfigError(f'{where}: physics_profile must be a collection scenario id, '
                                      f'got {config[field]!r}')
            continue
        if field in config and not isinstance(config[field], dict):
            raise TaskConfigError(f'{where}: {field} must be a mapping, got {config[field]!r}')
    layout = config.get('layout', {})
    if 'randomization' in layout:
        raise TaskConfigError(f'{where}: randomization is a top-level field in schema {SCHEMA_VERSION}, '
                              'not part of layout')
    from humanoid_newton.runtime.task_randomization import validate_task_randomization
    from humanoid_newton.runtime.task_scene_layout import validate_task_scene_layout
    try:
        validate_task_scene_layout(layout)
    except ValueError as exc:
        raise TaskConfigError(f'{where}: layout: {exc}') from exc
    try:
        validate_task_randomization(config.get('randomization', {}), layout)
    except ValueError as exc:
        raise TaskConfigError(f'{where}: randomization: {exc}') from exc
    contacts = config.get('contacts', {})
    overrides = contacts.get('overrides', [])
    if set(contacts) - {'overrides'} or not isinstance(overrides, list):
        raise TaskConfigError(f'{where}: contacts accepts an overrides list')
    for override in overrides:
        if not isinstance(override, dict) or ('shape' in override) == ('body' in override):
            raise TaskConfigError(f'{where}: each contact override requires one shape or body selector')
    for field in ('success', 'expert', 'episode', 'qa', 'contacts'):
        _check_values(config.get(field, {}), field, where)
    _positive(config, 'episode', 'max_duration_s', where)
    notices = _validate_qa(config.get('qa', {}), where)
    speed = _positive(config, 'expert', 'speed_mps', where)
    if speed is not None and speed < SONIC_MIN_SPEED_MPS:
        notices.append(f'expert.speed_mps {speed} is below the SONIC slow-walk floor {SONIC_MIN_SPEED_MPS} m/s '
                       '(the planner stands still and walks stall)')
    return notices


def _positive(config: dict, section: str, key: str, where: str) -> float | None:
    """An optional scalar ``config[section][key]``: a positive finite number, or None when absent."""
    value = config.get(section, {}).get(key)
    if value is not None and (not _is_number(value) or value <= 0):
        raise TaskConfigError(f'{where}: {section}.{key} must be a positive number, got {value!r}')
    return value


def _validate_qa(qa: dict, where: str) -> list[str]:
    """``qa``: ``movable_objects`` (object_pose labels the task may move; collect/qa.py) and ``min_pelvis_z_m``
    (overrides the collect profile). The prop tolerance belongs to the collect profile, not to a task."""
    unknown = sorted(set(qa) - set(QA_FIELDS))
    if unknown:
        hint = '; prop_tolerance_m is set by the collect profile (configs/collect)' if 'prop_tolerance_m' in qa else ''
        raise TaskConfigError(f'{where}: unknown qa fields {unknown}; allowed: {list(QA_FIELDS)}{hint}')
    movable = qa.get('movable_objects', [])
    if (not isinstance(movable, list) or len(set(map(str, movable))) != len(movable)
            or not all(isinstance(label, str) and label.strip('/') for label in movable)):
        raise TaskConfigError(f'{where}: qa.movable_objects must be a list of unique non-empty labels, got {movable!r}')
    height = _positive({'qa': qa}, 'qa', 'min_pelvis_z_m', where)
    if height is not None and height >= STANDING_PELVIS_Z_M:
        return [f'qa.min_pelvis_z_m {height} is not below the standing pelvis height (~{STANDING_PELVIS_Z_M} m under '
                'SONIC): every episode would fail the robot_standing gate']
    return []


def load_task_config(task_id: str, config_dir: Path | None = None) -> dict:
    """The parsed and validated ``configs/tasks/<task_id>.yaml``."""
    path = task_config_path(task_id, config_dir)
    config = _read_yaml(path)
    validate_task_config(config, task_id, source=_relative(path))
    return config


def layout_task(task_config: dict) -> dict:
    """The legacy task form that ``task_scene_layout`` and ``task_randomization`` read.

    ``{'id', 'scene_layouts': {scene: layout + randomization}}``. A task always applies its layout; a missing
    ``layout`` is ``{}``: background, furniture and fixed objects stay, the scene's instances and articulated
    prop load only when the layout keeps them (tasks own their objects).
    """
    layout = dict(task_config.get('layout') or {})
    if task_config.get('randomization'):
        layout['randomization'] = task_config['randomization']
    return {'id': task_config['id'], 'scene_layouts': {task_config['scene']: layout}}


def compose_task_scene(task_config: dict) -> dict:
    """The scene definition with the task layout applied (configuration only)."""
    from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
    return apply_task_scene_layout(load_scene_config(task_config['scene']), layout_task(task_config))


def load_task_class(task_id: str) -> type:
    """``humanoid_newton.tasks.<id>.<id>``, a ``TaskEnv`` subclass (RoboDojo: module == class == id)."""
    module_name = f'humanoid_newton.tasks.{check_task_id(task_id)}'
    try:
        found = importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:  # no humanoid_newton.tasks package
        found = False
    if not found:
        raise TaskConfigError(f'Task {task_id!r} has no module src/humanoid_newton/tasks/{task_id}.py')
    module = importlib.import_module(module_name)
    cls = getattr(module, task_id, None)
    if not isinstance(cls, type):
        raise TaskConfigError(f'{module_name} defines no class {task_id!r} (class name == module name == task id)')
    from humanoid_newton.env.task_env import TaskEnv
    if not issubclass(cls, TaskEnv):
        raise TaskConfigError(f'{module_name}.{task_id} is not a TaskEnv subclass')
    return cls


def load_task(task_id: str, run: dict | None = None):
    """Validated configuration + task class -> an instance; no GPU work happens before ``setup()``."""
    config = load_task_config(task_id)
    return load_task_class(task_id)(config, dict(run or {}))


def is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    with path.open('rb') as stream:
        return stream.read(len(_LFS_POINTER)) == _LFS_POINTER


def _distribution_check(scene_id: str, names: list | None, distribution: dict) -> Check:
    if names is None:
        return Check('payload (distribution)', 'skip',
                     f'{scene_id} is not in assets/distribution.json (local-only scene); entry files below')
    missing = [name for name in names if not (REPO_ROOT / name).is_file()]
    differ = [name for name in names if name not in missing
              and (REPO_ROOT / name).stat().st_size != distribution['files'][name]['size_bytes']]
    if missing:
        return Check('payload (distribution)', 'fail', f'{len(missing)} of {len(names)} pinned files missing '
                     f'(first: {missing[0]}); run bash install.sh --scene {scene_id}')
    if differ:
        return Check('payload (distribution)', 'warn', f'{len(names)} pinned files present; {len(differ)} differ in '
                     f'size from the pinned release (local edits or newer builds; first: {differ[0]})')
    return Check('payload (distribution)', 'ok', f'{len(names)} pinned files present')


def scene_payload_checks(scene_id: str, scene: dict | None = None) -> list[Check]:
    """Scene files present: the pinned file list in ``assets/distribution.json`` (sizes only; ``bash install.sh
    --scene <id> --check`` compares hashes) and the entry files the scene loader resolves through the asset
    catalog (``scene``: a composed task scene, else the registered scene)."""
    checks = []
    try:
        distribution = json.loads((REPO_ROOT / 'assets/distribution.json').read_text())
        checks.append(_distribution_check(scene_id, distribution['scenes'].get(scene_id), distribution))
    except (OSError, KeyError, ValueError) as exc:
        checks.append(Check('payload (distribution)', 'fail', f'assets/distribution.json unusable: '
                            f'{type(exc).__name__}: {exc}'))
    from humanoid_newton.runtime.project_catalog import asset_file, validate_scene_instances
    try:
        scene = scene if scene is not None else load_scene_config(scene_id)
        pointers = []
        for field in ('background_field', 'collision_field'):
            path = asset_file(scene['background_asset'], scene[field])
            if is_lfs_pointer(path):
                pointers.append(_relative(path))
        if scene['compiler'] == 'gaussian_floor_v1':
            from humanoid_newton.engine.gaussian_scene import validate_gaussian_scene
            validate_gaussian_scene(scene)
        else:
            validate_scene_instances(scene)
    except (OSError, KeyError, ValueError) as exc:
        checks.append(Check('payload (entry files)', 'fail', f'{type(exc).__name__}: {exc}'))
        return checks
    if pointers:
        checks.append(Check('payload (entry files)', 'fail',
                            f'Git LFS pointers; run bash install.sh --scene {scene_id}: {pointers}'))
    else:
        objects = len(scene.get('instances', [])) + len(scene.get('fixed_objects', [])) + bool(scene.get('articulated'))
        checks.append(Check('payload (entry files)', 'ok',
                            f'background, collision and {objects} object entry files resolve ({scene["compiler"]})'))
    return checks


def check_task(task_id: str) -> list[Check]:
    """CPU checks of one task, in order; later checks are skipped when the configuration is invalid."""
    checks = []
    try:
        path = task_config_path(task_id)
        config = _read_yaml(path)
        notices = validate_task_config(config, task_id, source=_relative(path))
    except TaskConfigError as exc:
        return [Check('config', 'fail', str(exc))]
    checks.append(Check('config', 'ok', f'{_relative(path)} (schema {SCHEMA_VERSION})'))
    checks += [Check('config', 'warn', notice) for notice in notices]
    try:
        scene = load_scene_config(config['scene'])
    except (OSError, ValueError) as exc:
        return [*checks, Check('scene', 'fail', str(exc))]
    checks.append(Check('scene', 'ok', f'{config["scene"]} ({scene["compiler"]}) registered in configs/index.json'))
    try:
        composed = compose_task_scene(config)
    except (OSError, KeyError, ValueError) as exc:
        checks.append(Check('layout', 'fail', f'{type(exc).__name__}: {exc}'))
        composed = None
    else:
        pose = composed.get('robot_initial_pose') or {}
        position, rotation = pose.get('position', [None] * 3), pose.get('rotation_deg', [None] * 3)
        checks.append(Check('layout', 'ok', f'applies: {len(composed.get("instances", []))} instances, '
                            f'{len(composed.get("fixed_objects", []))} fixed objects, articulated '
                            f'{"kept" if composed.get("articulated") else "removed"}, robot start '
                            f'({position[0]}, {position[1]}) m yaw {rotation[2]} deg'))
    checks += scene_payload_checks(config['scene'], composed)
    from humanoid_newton.env.seed import resolve_episode, task_levels
    levels = task_levels(config)
    try:
        episode = resolve_episode(config, 0, levels)
    except (KeyError, ValueError) as exc:
        checks.append(Check('randomization', 'fail', f'{"+".join(levels)} seed 0: {exc}'))
    else:
        start = episode['robot_start']
        detail = (f'levels {"+".join(levels) or "none"}; seed 0 robot start ({start["position_xy_m"][0]:.3f}, '
                  f'{start["position_xy_m"][1]:.3f}) m yaw {start["yaw_deg"]:.1f} deg, '
                  f'{len(episode["free_bodies"])} free bodies moved')
        checks.append(Check('randomization', 'ok', detail))
        checks += [Check('randomization', 'warn', notice) for notice in episode['notices']]
    try:
        cls = load_task_class(task_id)
    except TaskConfigError as exc:
        checks.append(Check('task class', 'fail', str(exc)))
    except Exception as exc:  # the task module itself fails to import: report it as this check's result
        checks.append(Check('task class', 'fail', f'importing humanoid_newton.tasks.{task_id}: '
                            f'{type(exc).__name__}: {exc}'))
    else:
        checks.append(Check('task class', 'ok', f'{cls.__module__}.{cls.__name__}'))
    return checks
