"""Run pinned original SIMPLE Tasks/DR with an explicit Newton robot boundary.

Task, DR, actor and sensor method bodies are imported unchanged. Only enumerated eager
package initializers and the robot simulator implementation are substituted.
The process is bound to one SIMPLE checkout and canonical data root.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import importlib
import importlib.machinery
from pathlib import Path
import subprocess
import sys
from threading import RLock
from types import ModuleType

from .fixtures import SIMPLE_COMMIT, TASKS, sha256, validate_environment_config

_LOCK = RLock()
_ROOTS = None
_SKIPPED = ('simple.robots', 'simple.tasks', 'simple.agents', 'simple.envs', 'simple.envs.wrappers')


def _bootstrap(simple_root: Path, data_root: Path):
    global _ROOTS
    roots = (simple_root.resolve(), data_root.resolve())
    if _ROOTS is not None:
        if roots != _ROOTS:
            raise RuntimeError('SIMPLE source/data roots cannot change within one process')
        return
    head = subprocess.check_output(['git', '-C', str(simple_root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != SIMPLE_COMMIT:
        raise ValueError(f'SIMPLE source revision mismatch: {head}')
    dirty = subprocess.check_output(['git', '-C', str(simple_root), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if dirty:
        raise ValueError('SIMPLE tracked source must remain clean')
    source = simple_root / 'src'
    existing = sys.modules.get('simple')
    if existing and Path(existing.__file__).resolve() != (source / 'simple/__init__.py').resolve():
        raise RuntimeError('A different SIMPLE source is already imported')
    sys.path.insert(0, str(source))
    importlib.import_module('simple')
    for name in _SKIPPED:
        if name in sys.modules:
            if not getattr(sys.modules[name], '_newton_initializer_bypass', False):
                raise RuntimeError(f'{name} initializer already executed; start a clean process')
            continue
        package = ModuleType(name)
        package.__path__ = [str(source / name.replace('.', '/'))]
        package.__package__ = name
        package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        package._newton_initializer_bypass = True
        sys.modules[name] = package
        parent, child = name.rsplit('.', 1)
        setattr(sys.modules[parent], child, package)
    utils = importlib.import_module('simple.utils')

    def resolve_data_path(rel_path=None, create_if_not_exist=False, auto_download=False):
        path = (data_root / (rel_path or '')).resolve()
        if not path.is_relative_to(data_root.resolve()):
            raise ValueError('SIMPLE data path escapes canonical root')
        if not path.exists():
            raise FileNotFoundError(f'Missing materialized SIMPLE asset (downloads disabled): {path}')
        return str(path)

    utils.get_data_dir = lambda: data_root
    utils.resolve_data_path = resolve_data_path
    _ROOTS = roots


def _robot_metadata(simple_root, uid):
    """Evaluate only original declarative robot constants/config, never its methods.

    This is the approved robot boundary, not an alternative Task implementation.
    The selected AST assignment names and exact source hash are in the contract.
    """
    source = simple_root / f'src/simple/robots/{uid}.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    combo = importlib.import_module('simple.robots.controllers.combo')
    eef = importlib.import_module('simple.robots.controllers.eef')
    qpos = importlib.import_module('simple.robots.controllers.qpos')
    env = {'WholeBodyEEFControllerCfg': combo.WholeBodyEEFControllerCfg,
           'DexHandEEFControllerCfg': eef.DexHandEEFControllerCfg,
           'PDJointPosControllerCfg': qpos.PDJointPosControllerCfg}
    selected = []
    names = []
    fields = {'uid', 'label', 'wholebody_dof', 'dof', 'robot_cfg', 'mjcf_path', 'usd_path',
              'robot_ns', 'hand_yaml', 'hand_uid', 'hand_dof', 'pregrasp_distance',
              'wrist_camera_orientation', 'head_camera_orientation', 'init_joint_states',
              'joints_names', 'joint_names', 'hand_names', 'robot_eef_offset', 'controller_cfg',
              'hand_prim_path', 'eef_prim_path', 'wrist_cam_link', 'z_offset',
              'LEFT_ARM_EE_LINK', 'RIGHT_ARM_EE_LINK', 'joint_limits', 'FRANKA_FINGER_LENGTH'}
    class_node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in ('G1Wholebody', 'G1Sonic'))
    for node in list(tree.body) + list(class_node.body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name, value = node.target.id, node.value
        else:
            continue
        if name in fields or name.endswith('_JOINTS'):
            selected.append(ast.copy_location(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value), node))
            names.append(name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(source), 'exec'), env)
    head_property = next(node for node in class_node.body if isinstance(node, ast.FunctionDef) and node.name == 'head_cam_link')
    env['head_cam_link'] = ast.literal_eval(next(node.value for node in head_property.body if isinstance(node, ast.Return)))
    metadata = {name: env[name] for name in names if name in fields}
    metadata['head_cam_link'] = env['head_cam_link']
    metadata['joint_names'] = metadata.get('joint_names', metadata.get('joints_names'))
    return metadata, {'source': str(source.relative_to(simple_root)), 'sha256': sha256(source),
                      'class': class_node.name, 'selected_assignments': names, 'selected_properties': ['head_cam_link']}


def _make_robot(simple_root, uid):
    Robot = importlib.import_module('simple.core.robot').Robot
    protocols = importlib.import_module('simple.robots.protocols')
    metadata, contract = _robot_metadata(simple_root, uid)

    class NewtonRobot(protocols.Humanoid, Robot, protocols.Controllable):
        def __init__(self):
            self.__dict__.update(deepcopy(metadata))
            Robot.__init__(self, self.uid, self.dof)
            self._controller = None
            self.reset_hook = None
            self.spawn_pose = None
            self.reset_count = 0
            self._pose_provider = None

        def reset(self, **kwargs):
            pose = kwargs.get('spawn_pose')
            if pose is None:
                if self._pose_provider is None:
                    raise RuntimeError('Robot reset requires a layout pose provider')
                pose = self._pose_provider()
            self.spawn_pose = deepcopy(pose)
            self.reset_count += 1
            self.command = self.desired_robot_pose = None
            self.target_waist_qpos = self.target_hand_qpos = None
            self.is_replay = self.is_eval = False
            self.count = 0
            if self.reset_hook is not None:
                self.reset_hook(spawn_pose=deepcopy(self.spawn_pose))

        def setup_control(self, *args, **kwargs):
            raise NotImplementedError('Attach the validated Newton control bridge')

        def apply_action(self, *args, **kwargs):
            raise NotImplementedError('Actions must use the validated Newton control bridge')

    return NewtonRobot(), contract


class TaskRuntimeAdapter:
    def __init__(self, simple_root: Path, data_root: Path, task_id: str):
        if task_id not in TASKS:
            raise ValueError(f'Unknown Newton task ID: {task_id}')
        self.simple_root, self.data_root = Path(simple_root).resolve(), Path(data_root).resolve()
        self.task_id, self.definition = task_id, TASKS[task_id]
        with _LOCK:
            _bootstrap(self.simple_root, self.data_root)
            module = importlib.import_module(self.definition.module)
            clazz = getattr(module, self.definition.class_name)
            self.robot, self._robot_contract = _make_robot(self.simple_root, self.definition.robot_uid)
            self.task = clazz.__new__(clazz)
            for name in ('metadata', 'robot_cfg', 'sensor_cfgs', 'dr_cfgs'):
                setattr(self.task, name, deepcopy(getattr(clazz, name)))
            self.robot._pose_provider = lambda: self.task.layout.robot.pose
            with self._registry_binding():
                clazz.__init__(self.task, render_hz=self.definition.render_hz)
        self._last_options = None

    @contextmanager
    def _registry_binding(self):
        registry = importlib.import_module('simple.robots.registry').RobotRegistry
        uid = self.definition.robot_uid
        marker = object()
        previous_class = registry._registry.get(uid, marker)
        previous_instance = registry._instances.get(uid, marker)
        registry._registry[uid] = type(self.robot)
        registry._instances[uid] = self.robot
        try:
            yield
        finally:
            for mapping, previous in ((registry._registry, previous_class), (registry._instances, previous_instance)):
                if previous is marker:
                    mapping.pop(uid, None)
                else:
                    mapping[uid] = previous

    def reset(self, seed=None, options=None):
        if options is None:
            if self._last_options is None:
                raise ValueError('Recorded environment_config required for first reset')
            options = self._last_options
        options = deepcopy(options)
        config = validate_environment_config(options.get('state_dict'))
        if config['uid'] != self.definition.uid:
            raise ValueError(f'Fixture task uid mismatch: {config["uid"]}')
        if options.get('dr_level') is not None:
            raise ValueError('Recorded replay cannot rerandomize dr_level')
        if self.definition.robot_uid not in config['dr_state_dict']['spatial']:
            raise ValueError('Recorded spatial state is missing the selected robot pose')
        state = config['dr_state_dict']
        missing = set(self.task.dr.randomizers) - set(state)
        unset = {name for name in self.task.dr.randomizers if state.get(name) is None and name != 'camera'}
        if missing or unset:
            raise ValueError(f'Recorded randomizer state missing/unset: {sorted(missing | unset)}')
        options['state_dict'] = config
        with _LOCK, self._registry_binding():
            self.task.robot = self.robot
            self.task.reset(seed=seed, options=options)
        self._last_options = deepcopy(options)
        return self.task.layout

    @property
    def contract(self):
        files = {}
        source = self.simple_root / 'src'
        for name, module in tuple(sys.modules.items()):
            path = getattr(module, '__file__', None)
            if name.startswith('simple.') and path and Path(path).resolve().is_relative_to(source):
                relative = str(Path(path).resolve().relative_to(self.simple_root))
                files[relative] = sha256(Path(path))
        return {'task_id': self.task_id, 'definition': asdict(self.definition), 'simple_commit': SIMPLE_COMMIT,
                'simple_root': str(self.simple_root), 'data_root': str(self.data_root),
                'source_files_sha256': files, 'skipped_package_initializers': [name + '.__init__' for name in _SKIPPED],
                'skipped_initializers_sha256': {name: sha256(source / name.replace('.', '/') / '__init__.py') for name in _SKIPPED},
                'robot_substitution': self._robot_contract,
                'robot_models_sha256': {getattr(self.robot, name): sha256(self.data_root / getattr(self.robot, name)) for name in ('mjcf_path', 'usd_path')},
                'source_default_render_hz': type(self.task).metadata.get('render_hz'),
                'replay_render_hz': self.definition.render_hz,
                'robot_runtime_class': type(self.robot).__qualname__, 'joint_names': list(self.robot.joint_names),
                'controller': 'original controller configuration/action space; Newton bridge required for actuation',
                'data_resolver': 'canonical existing paths only; implicit downloads/creation disabled',
                'config_isolation': ['metadata', 'robot_cfg', 'sensor_cfgs', 'dr_cfgs'],
                'original_task_methods': True, 'original_dr_and_actors': True}
