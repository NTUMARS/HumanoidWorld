"""Bounded Newton experiment on the existing H2 + Sharpa source robot.

The original combined URDF is imported once; no MJCF/USD/model is generated or
copied. Native SONIC owns only the named body/head effort channels. The existing
i4h hand gains hold 44 independent open-finger position targets. CPU physics
keeps the policy's GPU environment separate and provides an offline check mode.
"""
from __future__ import annotations

import tempfile
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import signal
import sys
import threading
import time
import traceback

import numpy as np
import yaml

from h2_sonic_sharpa_contract import bind_newton_model, load_contract

ROOT = Path(__file__).resolve().parents[2]


LAYOUT_OBJECT_FIELDS = {'position_m', 'rotation_deg', 'adapter_usd'}
LAYOUT_SPAWN_FIELDS = {'position_xy_m', 'yaw_deg'}
LAYOUT_RENDER_FIELDS = {'world_camera', 'follow_camera', 'hand_camera', 'third_person_camera'}


def apply_layout(config, layout, config_bytes):
    """Merge a sampled per-episode layout (``layout.json``) onto the registered experiment config in memory.

    Varied-placement data collection: the episode keeps only its sampled values; the
    registered config file is never copied or edited. A layout may move registered objects (``position_m``,
    ``rotation_deg``, a derived ``adapter_usd`` under ``cache/derived/``), the robot spawn and the render cameras, and
    must name the sha256 of the registered config it was sampled for.
    """
    from copy import deepcopy
    if layout.get('schema_version') != 1 or layout.get('kind') != 'h2_sharpa_layout':
        raise ValueError('Unknown H2 + Sharpa layout schema')
    if layout.get('base_config_sha256') != hashlib.sha256(config_bytes).hexdigest():
        raise ValueError('The layout was sampled for another version of the registered experiment config')
    config = deepcopy(config)
    overrides = config.setdefault('layout_overrides', {})
    entries = {item['name']: item for key in ('add_instances', 'add_fixed_objects') for item in overrides.get(key, [])}
    for name, fields in layout.get('objects', {}).items():
        if name not in entries or set(fields) - LAYOUT_OBJECT_FIELDS:
            raise ValueError(f'Layout object {name!r} is not registered or sets unsupported fields {sorted(fields)}')
        if 'adapter_usd' in fields and not Path(fields['adapter_usd']).as_posix().startswith('cache/derived/'):
            raise ValueError('A layout adapter_usd must be a derived variant under cache/derived/')
        for key in ('position_m', 'rotation_deg'):
            if key in fields and (len(fields[key]) != 3 or not np.isfinite(fields[key]).all()):
                raise ValueError(f'Layout {name}.{key} must be three finite numbers')
        entries[name].update(deepcopy(fields))
    spawn = layout.get('robot_spawn', {})
    if set(spawn) - LAYOUT_SPAWN_FIELDS:
        raise ValueError(f'Layout robot_spawn sets unsupported fields {sorted(spawn)}')
    config['robot_spawn'] = dict(config['robot_spawn'], **deepcopy(spawn))
    render = layout.get('render', {})
    if set(render) - LAYOUT_RENDER_FIELDS:
        raise ValueError(f'Layout render sets unsupported cameras {sorted(render)}')
    config['render'] = dict(config['render'], **deepcopy(render))
    return config


def resolve_derived_variants(config):
    """Resolve a registered object's ``derived_variant`` (keyword arguments of its asset builder's ``derived_usd``)
    into an ``adapter_usd`` under ``cache/derived/``.

    The variant is built once by the asset's own registered builder (for example the power strip for a socket far
    from the table's south edge, bulb handover task); the registered config names only the parameters, so
    it never goes stale when the builder changes. A layout that sets ``adapter_usd`` itself takes precedence."""
    import importlib.util
    from copy import deepcopy
    overrides = config.get('layout_overrides', {})
    if not any('derived_variant' in item for key in ('add_instances', 'add_fixed_objects')
               for item in overrides.get(key, [])):
        return config
    sys.path.insert(0, str(ROOT / 'src'))
    from humanoid_newton.runtime.project_catalog import asset_metadata
    config = deepcopy(config)
    for key in ('add_instances', 'add_fixed_objects'):
        for item in config['layout_overrides'].get(key, []):
            variant = item.pop('derived_variant', None)
            if variant is None or 'adapter_usd' in item:
                continue
            builder = (ROOT / asset_metadata(item['asset_id'])['files']['builder']).resolve()
            if not builder.is_relative_to(ROOT / 'assets'):
                raise ValueError(f'{item["name"]}: the variant builder must be a registered asset builder')
            spec = importlib.util.spec_from_file_location(f'derived_variant_{item["name"]}', builder)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            item['adapter_usd'] = Path(module.derived_usd(**variant)).resolve().relative_to(ROOT).as_posix()
    return config


def load_experiment(path, layout=None):
    """Resolve an optional experiment's layout through the shared task-scene contract.

    ``layout`` (a ``layout.json`` path or dict) merges one sampled per-episode placement (``apply_layout``)."""
    if path is None:
        return None
    from copy import deepcopy
    sys.path.insert(0, str(ROOT / 'src'))
    from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
    path = Path(path).resolve()
    config_bytes = path.read_bytes()
    config = json.loads(config_bytes)
    if config.get('schema_version') != 1:
        raise ValueError('Unknown H2 scene experiment schema')
    layout_record = None
    if layout is not None:
        layout_path = None
        if not isinstance(layout, dict):
            layout_path = Path(layout).resolve()
            layout = json.loads(layout_path.read_text())
        config = apply_layout(config, layout, config_bytes)
        layout_record = dict(layout=layout, layout_path=str(layout_path) if layout_path else None,
                             base_config_sha256=layout['base_config_sha256'])
    config = resolve_derived_variants(config)
    index = json.loads((ROOT / 'configs/index.json').read_text())
    scene = json.loads((ROOT / 'configs' / index['scenes'][config['scene']]).read_text())
    if config.get('layout_reference') is None:
        # Walking-only experiments keep the registered scene and its fixed objects; optional overrides only
        # select registered asset fields (for example the halfspace collision floor).
        overrides = deepcopy(config.get('layout_overrides', {}))
        scene = apply_task_scene_layout(scene, {'id': config['id'], 'scene_layouts': {scene['id']: overrides}}
                                        if overrides else {'id': config['id']})
        return dict(config=config, config_path=str(path.relative_to(ROOT)), scene_definition=scene,
                    **(layout_record or {}))
    reference = (ROOT / config['layout_reference']).resolve()
    if not reference.is_relative_to(ROOT):
        raise ValueError('Scene layout reference must be project-owned')
    task = yaml.safe_load(reference.read_text())
    layout = deepcopy(task['layout'])
    layout.update(deepcopy(config.get('layout_overrides', {})))
    scene = apply_task_scene_layout(scene, {
        'id': config['id'], 'scene_layouts': {scene['id']: layout}})
    return dict(config=config, config_path=str(path.relative_to(ROOT)), scene_definition=scene,
                **(layout_record or {}))


FINGERS = ('index', 'middle', 'ring', 'pinky', 'thumb')


def exercise_hand_target(names, lower, upper, keyframes, elapsed):
    """Independent Sharpa targets from normalized flexion keyframes (0 open, 1 at the flexion limit).

    Each keyframe is ``{"t": seconds, "<finger>": fraction}`` for index/middle/ring/pinky/thumb (missing = 0).
    Flexion joints (FE, PIP, DIP, IP, pinky CMC) move toward their upper limit; abduction (AA) joints stay at 0.
    Interpolation between keyframes is smoothstep; this only sets position targets.
    """
    times = [float(frame['t']) for frame in keyframes]
    index = int(np.clip(np.searchsorted(times, elapsed, side='right') - 1, 0, len(times) - 1))
    following = min(index + 1, len(times) - 1)
    span = times[following] - times[index]
    alpha = float(np.clip((elapsed - times[index]) / span, 0., 1.)) if span > 0 else 0.
    alpha = alpha * alpha * (3. - 2. * alpha)
    fraction = {finger: (1. - alpha) * float(keyframes[index].get(finger, 0.))
                + alpha * float(keyframes[following].get(finger, 0.)) for finger in FINGERS}
    target = np.zeros(len(names))
    for slot, name in enumerate(names):
        finger = next((item for item in FINGERS if f'_{item}_' in name), None)
        if finger is None or '_AA' in name:
            continue
        target[slot] = fraction[finger] * upper[slot]
    return np.clip(target, lower, upper)


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


class StatusWriter:
    """Write live status files off the pacing thread, keeping only the newest content per path.

    Every realtime stall seen on this host (41 ms to 1.2 s) fell in a section
    that writes these files, never in physics; the long ones coincided with
    another session loading large checkpoints. A blocked write now stalls
    only this thread, which releases the GIL while blocked in the kernel.
    """

    def __init__(self):
        self.pending, self.condition = {}, threading.Condition()
        self.closed, self.error = False, None
        self.thread = threading.Thread(target=self._run, name='h2-status-writer', daemon=True)
        self.thread.start()

    def put(self, path, data):
        text = json.dumps(data, indent=2) + '\n'
        with self.condition:
            self.pending[path] = text
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                while not self.pending and not self.closed:
                    self.condition.wait()
                if not self.pending:
                    return
                path, text = self.pending.popitem()
            try:
                temporary = path.with_suffix('.tmp')
                temporary.write_text(text)
                temporary.replace(path)
            except Exception as error:
                self.error = self.error or f'{type(error).__name__}: {error}'

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()
        return self.error


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def state_layout(sim):
    """Index arrays and names that make ``combined_states.npz`` self-describing (joint_q/qd -> DDS body, hands)."""
    return dict(body_joint_names=np.asarray(sim.bound.source.body_names),
                hand_joint_names=np.asarray(sim.bound.source.hand_names),
                body_q_indices=np.asarray(sim.bound.body_q_indices), body_qd_indices=np.asarray(sim.bound.body_qd_indices),
                hand_q_indices=np.asarray(sim.bound.hand_q_indices), hand_qd_indices=np.asarray(sim.bound.hand_qd_indices),
                root_q_start=np.asarray(sim.root_q), root_body=np.asarray(sim.root_body))


def skill_status_json(status):
    """Compact skill-server status of one 50 Hz record: command id, name, label and state."""
    status = status or {}
    return json.dumps(dict(id=status.get('id'), name=status.get('name'), state=status.get('state'),
                           label=status.get('label')))


class SectionTimings:
    """Bounded wall-time accounting; never modifies pacing or physics."""

    def __init__(self):
        self.sections = {}

    def add(self, name, seconds, physics_step):
        row = self.sections.setdefault(name, dict(samples=0, total_s=0., max_s=0., max_at_physics_step=None))
        row['samples'] += 1
        row['total_s'] += float(seconds)
        if seconds > row['max_s']:
            row.update(max_s=float(seconds), max_at_physics_step=int(physics_step))

    def summary(self):
        return {name: dict(samples=row['samples'], mean_ms=1000.*row['total_s']/row['samples'],
                           total_s=row['total_s'], max_ms=1000.*row['max_s'],
                           max_at_physics_step=row['max_at_physics_step'])
                for name, row in self.sections.items()}


def source_fingerprints(experiment_path=None, layout_path=None):
    """Record the exact prototype sources selected before this worker starts."""
    files = [ROOT / 'evaluation/runners' / ('h2_sonic_sharpa_' + name + '.py')
             for name in ('run', 'sim', 'contract', 'plant')]
    helper = ROOT / 'evaluation/runners/h2_sharpa_skills.py'
    if experiment_path:
        files += [helper, ROOT / 'evaluation/runners/h2_sonic_sharpa_navigation.py',
                  ROOT / 'evaluation/runners/h2_sharpa_planning.py', ROOT / 'evaluation/runners/h2_sharpa_skill_server.py',
                  ROOT / 'src/humanoid_newton/engine/screw_coupling.py',
                  ROOT / 'src/humanoid_newton/engine/pour_coupling.py', Path(experiment_path).resolve()]
    if layout_path:
        files.append(Path(layout_path).resolve())
    return {(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def hand_parameters(path):
    """Read the pinned existing hand actuator without importing Isaac Sim."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id == 'H2_SHARPA_CFG' for target in node.targets):
            continue
        actuators = next(item.value for item in node.value.keywords if item.arg == 'actuators')
        hands = next(value for key, value in zip(actuators.keys, actuators.values)
                     if isinstance(key, ast.Constant) and key.value == 'hands')
        return {item.arg: ast.literal_eval(item.value) for item in hands.keywords
                if item.arg in ('stiffness', 'damping', 'effort_limit', 'velocity_limit', 'armature', 'friction')}
    raise ValueError('The pinned source has no H2_SHARPA_CFG hand actuator')


def repair_midphase_bvh(model) -> dict:
    """Recompute every body's midphase BVH boxes (``bvh_aabb``, in the body's inertial frame) from the current geom and
    inertial frames of a compiled MuJoCo model, bottom-up; returns the number of nodes changed and the largest change.

    MuJoCo builds these boxes at compile time; SolverMuJoCo then rewrites ``body_ipos``/``body_iquat`` from the Newton
    model, which leaves boxes that no longer bound their geoms, and the midphase culls real contacts (bottle-cap task,
    fingertip pads 4-7 mm inside the cap produced no contact). Mesh-internal BVHs are in geom frames and
    unaffected."""
    from scipy.spatial.transform import Rotation as _Rotation

    def mat(quat_wxyz):
        return _Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()

    corners = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    changed, largest = 0, 0.
    for body in range(model.nbody):
        start, count = int(model.body_bvhadr[body]), int(model.body_bvhnum[body])
        if count <= 0:
            continue
        ipos, imat = model.body_ipos[body], mat(model.body_iquat[body])
        boxes = {}

        def node_box(node):
            if node in boxes:
                return boxes[node]
            geom = int(model.bvh_nodeid[node])
            if geom >= 0:
                local = model.geom_aabb[geom]
                points = model.geom_pos[geom] + (local[:3] + corners * local[3:]) @ mat(model.geom_quat[geom]).T
                points = (points - ipos) @ imat
                box = (points.min(0), points.max(0))
            else:
                children = [int(c) for c in model.bvh_child[node] if int(c) >= 0]
                parts = [node_box(start + c) for c in children]
                box = (np.min([b[0] for b in parts], axis=0), np.max([b[1] for b in parts], axis=0))
            boxes[node] = box
            return box

        for node in range(start, start + count):
            low, high = node_box(node)
            value = np.r_[(low + high) / 2., (high - low) / 2.]
            delta = float(np.abs(model.bvh_aabb[node] - value).max())
            if delta > 1.e-9:
                changed += 1
                largest = max(largest, delta)
                model.bvh_aabb[node] = value
    return dict(nodes_changed=changed, largest_change_m=largest)


class CombinedSimulation:
    def __init__(self, frequency, device='cpu', passive_profile=None, experiment=None):
        if device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ.setdefault('WARP_CACHE_PATH', str(Path(tempfile.gettempdir()) / 'hb_h2_sharpa_warp'))
        import warp as wp
        import newton
        import mujoco
        from newton.solvers import SolverMuJoCo

        self.wp, self.newton, self.mujoco = wp, newton, mujoco
        newton.use_coord_layout_targets = True
        self.device = device
        self.dt = 1. / frequency
        self.experiment = load_experiment(experiment) if isinstance(experiment, (str, Path)) else experiment
        example = json.loads((ROOT / 'configs/examples/h2_sonic_sharpa.json').read_text())
        self.max_lag_s = example['realtime_max_lag_ms'] / 1000.
        sys.path.insert(0, str(ROOT / 'src'))
        from humanoid_newton.runtime.project_catalog import asset_file
        source_path = asset_file(example['robot_asset'], 'urdf')
        manifest = json.loads((ROOT / 'assets/robots/h2_sharpa/asset.json').read_text())
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != manifest['sha256']['urdf']:
            raise ValueError('The registered combined robot source hash changed')
        trace_config = json.loads((ROOT / example['body_reference']).read_text())
        self.trace = ROOT / trace_config['source']['checkout']
        self.native = yaml.safe_load((self.trace / 'config/sim/h2.yaml').read_text())
        i4h_config = json.loads((ROOT / example['hand_reference']).read_text())
        hand_source = ROOT / i4h_config['source']['checkout'] / 'arena/i4h_arena/embodiments/tablecloth.py'
        self.hand = hand_parameters(hand_source)
        source = load_contract(ROOT)
        builder = newton.ModelBuilder()
        # Match the native MuJoCo contact gap. Newton's 0.1 m default generates
        # hundreds of inactive pairs between nearby fingers on this source robot.
        builder.rigid_gap = 0.
        builder.add_urdf(str(source_path), floating=True, collapse_fixed_joints=True,
                         enable_self_collisions=True, mesh_maxhullvert=64)
        self.robot_body_count = builder.body_count
        bound = bind_newton_model(source, builder)
        selected_profile = passive_profile or example['body_passive_profile']
        if selected_profile == 'none':
            self.passive_receipt = {'profile_id': 'none', 'scope': 'Historical zero-passive diagnostic baseline'}
        else:
            from h2_sonic_sharpa_plant import load_native_joint_passives
            profile = load_native_joint_passives(
                ROOT, asset_file(example['robot_asset'], 'body_passive_profile'), source.body_names)
            if profile.profile_id != selected_profile:
                raise ValueError(f'Unexpected registered H2 passive profile: {selected_profile}')
            self.passive_receipt = profile.apply_to_builder(builder, bound)
        self.root_joint = next(index for index, kind in enumerate(builder.joint_type)
                               if kind == newton.JointType.FREE)
        self.root_body = builder.joint_child[self.root_joint]
        self.support_body = next(index for index, name in enumerate(builder.body_label)
                                 if str(name).rsplit('/', 1)[-1] == 'torso_link')
        root_q = builder.joint_q_start[self.root_joint]
        self.root_q = root_q
        from scipy.spatial.transform import Rotation
        self.spawn_rotation = Rotation.identity()
        self.spawn_translation = np.zeros(3)
        base = np.asarray(self.native['DEFAULT_BASE_POS'], dtype=float)
        if self.experiment:
            spawn = self.experiment['config']['robot_spawn']
            self.spawn_rotation = Rotation.from_euler('z', spawn['yaw_deg'], degrees=True)
            self.spawn_translation[:2] = np.asarray(spawn['position_xy_m']) - self.spawn_rotation.apply(base)[:2]
            self.spawn_translation[2] = float(spawn.get('ground_height_m', 0.))
        base = self.spawn_rotation.apply(base) + self.spawn_translation
        builder.joint_q[root_q:root_q + 7] = [*base, *self.spawn_rotation.as_quat()]
        for index, q_index in enumerate(bound.body_q_indices):
            builder.joint_q[int(q_index)] = float(source.default_body_position[index])
        for q_index in bound.hand_q_indices:
            builder.joint_q[int(q_index)] = 0.
        for index, dof in enumerate(bound.body_qd_indices):
            builder.joint_target_mode[int(dof)] = newton.JointTargetMode.EFFORT
            builder.joint_target_ke[int(dof)] = 0.
            builder.joint_target_kd[int(dof)] = 0.
            builder.joint_effort_limit[int(dof)] = float(source.body_effort_limit[index])
        for dof in bound.hand_qd_indices:
            builder.joint_target_mode[int(dof)] = newton.JointTargetMode.POSITION
            builder.joint_target_ke[int(dof)] = self.hand['stiffness']
            builder.joint_target_kd[int(dof)] = self.hand['damping']
            builder.joint_effort_limit[int(dof)] = self.hand['effort_limit']
            builder.joint_armature[int(dof)] = self.hand['armature']
            builder.joint_friction[int(dof)] = self.hand['friction']
        self.scene_builder, self.scene_stage = None, None
        if self.experiment:
            from pxr import Usd, UsdGeom, Work
            from humanoid_newton.engine.scene_builder import AssetSceneBuilder
            from humanoid_newton.runtime.project_catalog import build_project_scene
            from humanoid_newton.rendering.episode_render import _CpuBuilders
            Work.SetConcurrencyLimit(1)  # Existing native USD physics-parser safeguard.
            self.scene_stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(self.scene_stage, 'Z')
            UsdGeom.SetStageMetersPerUnit(self.scene_stage, 1.)
            self.scene_builder = AssetSceneBuilder(_CpuBuilders(), self.scene_stage)
            build_project_scene(self.scene_builder, self.experiment['scene_definition'])
            builder.add_builder(self.scene_builder.builder)
        else:
            floor = builder.ShapeConfig(mu=self.native['MUJOCO_FLOOR_FRICTION'][0])
            builder.add_ground_plane(cfg=floor)
        self.model = builder.finalize(device=device)
        self.bound = bind_newton_model(source, self.model)
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        # Contact model: TRACE native settings (MuJoCo defaults: pyramidal cone, impratio 1) unless the registered
        # experiment config sets ``physics`` (cone, impratio): the handover task's friction grips of the bulb crept and
        # fell out of the hand under the defaults.
        # HB_H2_SOLVER_OPTIONS (JSON, the same keys) overrides it for experiment-only A/B runs.
        self.solver_options = dict((self.experiment or {}).get('config', {}).get('physics', {}))
        self.solver_options.update(json.loads(os.environ.get('HB_H2_SOLVER_OPTIONS') or '{}'))
        if set(self.solver_options) - {'cone', 'impratio', 'midphase'}:
            raise ValueError(f'The H2 contact model accepts cone, impratio and midphase only: {self.solver_options}')
        # ``midphase`` (bottle-cap task): MuJoCo's per-body BVH midphase dropped real fingertip-cap contacts
        # (distal pads 4-7 mm inside the cap with no contact). The compiled BVH boxes are in each body's inertial frame,
        # and SolverMuJoCo rewrites ``body_iquat`` after compilation, so the boxes are stale (the cap's thin axis moved).
        # ``"repair"`` recomputes them from the current frames (``repair_midphase_bvh``, same cost as MuJoCo's default);
        # ``false`` disables the midphase (correct but 2.6x slower per step, 1.8 ms on the CPU worker). Configs without
        # the key keep the solver as it was (the bulb tasks).
        options = {k: v for k, v in self.solver_options.items() if k != 'midphase'}
        self.solver = SolverMuJoCo(self.model, use_mujoco_cpu=device == 'cpu', use_mujoco_contacts=True,
                                  njmax=example['constraint_buffer_rows'],
                                  nconmax=example['contact_buffer_points'],
                                  skip_visual_only_geoms=False,
                                  iterations=self.native['MUJOCO_ITERATIONS'],
                                  ls_iterations=self.native['MUJOCO_LS_ITERATIONS'], integrator='implicitfast',
                                  **options)
        midphase = self.solver_options.get('midphase', True)
        if midphase is not True and device != 'cpu':
            raise ValueError('physics.midphase other than true is implemented for the CPU MuJoCo solver only')
        if midphase is False:
            self.solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        elif midphase == 'repair':
            self.midphase_repair = repair_midphase_bvh(self.solver.mj_model)
        elif midphase is not True:
            raise ValueError(f'physics.midphase must be true, false or "repair": {midphase!r}')
        self.elapsed = 0.
        self.effort = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        self.body_force = np.zeros((self.model.body_count, 6), dtype=np.float32)
        self.last_body_effort = np.zeros(31)
        self.last_body_q_before = np.zeros(31)
        self.last_body_dq_before = np.zeros(31)
        self.hand_target = np.zeros(44, dtype=np.float32)
        self.targets = self.control.joint_target_q.numpy()
        self.targets[self.bound.hand_q_indices] = self.hand_target
        self.control.joint_target_q.assign(self.targets)
        self.source_hash = manifest['sha256']['urdf']
        self.initial_q = self.state.joint_q.numpy().copy()
        self.initial_qd = self.state.joint_qd.numpy().copy()
        self.initial_body_q = self.state.body_q.numpy().copy()
        self.body_labels = tuple(map(str, self.model.body_label))
        self.object_bodies = {}
        if self.experiment:
            for item in [*self.experiment['scene_definition'].get('instances', []),
                         *self.experiment['scene_definition'].get('fixed_objects', [])]:
                prefix = '/World/envs/env_0/objects/' + item['name']
                self.object_bodies[item['name']] = [i for i, label in enumerate(self.body_labels)
                                                   if label == prefix or label.startswith(prefix + '/')]
            articulation = self.experiment['scene_definition'].get('articulated')
            if articulation:
                prefix = '/World/envs/env_0/' + articulation['name']
                self.object_bodies[articulation['name']] = [i for i, label in enumerate(self.body_labels)
                                                          if label == prefix or label.startswith(prefix + '/')]
            # ``object_aliases`` (hammer-and-nail task): one body of a multi-body object as its own object
            # (pose, displacement), e.g. the nail of the articulated nail board. Opt-in per experiment config.
            for alias, spec in self.experiment['config'].get('object_aliases', {}).items():
                label = '/World/envs/env_0/objects/' + spec['object'] + '/' + spec['body']
                hits = [i for i, one in enumerate(self.body_labels) if one == label]
                if alias in self.object_bodies or len(hits) != 1:
                    raise ValueError(f'object alias {alias!r} must name one new body: {label} ({len(hits)} found)')
                self.object_bodies[alias] = hits
        # ``ratchet_joints`` (hammer-and-nail task): a driven one-DOF joint of a prop whose drive target slips
        # along ``direction`` once the drive force exceeds ``slip_force_n`` (engine.ratchet_joint; a nail in wood).
        self.ratchets = []
        if self.experiment:
            for item in self.experiment['config'].get('ratchet_joints', []):
                label = '/World/envs/env_0/objects/' + item['object'] + '/physics/' + item['joint']
                hits = [i for i, one in enumerate(map(str, self.model.joint_label)) if one == label]
                if len(hits) != 1:
                    raise ValueError(f'ratchet joint must resolve once: {label} ({len(hits)})')
                dof = int(self.model.joint_qd_start.numpy()[hits[0]])
                ke = float(self.model.joint_target_ke.numpy()[dof])
                if ke <= 0.:
                    raise ValueError(f'ratchet joint {label} needs a position drive')
                self.ratchets.append(dict(name=item['object'] + '/' + item['joint'],
                                          q=int(self.model.joint_q_start.numpy()[hits[0]]), ke=ke,
                                          slip=float(item['slip_force_n']), direction=float(item.get('direction', -1.)),
                                          limit=item.get('limit')))
        # Task-owned virtual screw threads (explicit wrench on the free part; see engine.screw_coupling).
        self.screws = []
        if self.experiment:
            from humanoid_newton.engine.screw_coupling import ScrewThread, ScrewThreadParams
            free_names = {item['name'] for item in self.experiment['scene_definition'].get('instances', [])}
            for item in self.experiment['config'].get('screw_threads', []):
                part, receptacle = (self.object_bodies[item[key]][0] for key in ('part', 'receptacle'))
                # A free receptacle (a hand-held bottle) gets the opposite wrench and relative damping;
                # a fixed one (the lamp socket) is unchanged.
                self.screws.append(dict(thread=ScrewThread(ScrewThreadParams(**item.get('params', {})), item['name']),
                                        part=part, receptacle=receptacle,
                                        com=self.model.body_com.numpy()[part].astype(float).copy(),
                                        receptacle_com=(self.model.body_com.numpy()[receptacle].astype(float).copy()
                                                        if item['receptacle'] in free_names else None)))
        # Task-owned virtual liquids (pour task; see engine.pour_coupling): volume state between a free
        # source and a cup, the liquid's weight as explicit wrenches on both bodies.
        self.pours = []
        if self.experiment:
            from humanoid_newton.engine.pour_coupling import PourCoupling, PourParams
            for item in self.experiment['config'].get('pour_liquids', []):
                source, target = (self.object_bodies[item[key]][0] for key in ('source', 'target'))
                coms = self.model.body_com.numpy()
                self.pours.append(dict(liquid=PourCoupling(PourParams(**item.get('params', {})), item['name']),
                                       source=source, target=target, com=coms[source].astype(float).copy(),
                                       target_com=coms[target].astype(float).copy()))
        self.joint_behaviors = None
        # _CpuBuilders only gains _joint_behaviors when a scene has articulated fixtures (EAI, not Ceramic Studio).
        behaviors = getattr(self.scene_builder.manager, '_joint_behaviors', None) if self.scene_builder else None
        if behaviors:
            from humanoid_newton.engine.joint_behaviors import JointBehaviors
            self.joint_behaviors = JointBehaviors(self.model, behaviors)
        self.graphs = {}
        self._contact_cache_time, self._contact_cache = None, None

    def set_hand_target(self, target):
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (44,) or not np.isfinite(target).all():
            raise ValueError('Independent Sharpa target must contain 44 finite joint radians')
        self.hand_target = target.copy()
        self.targets[self.bound.hand_q_indices] = target
        self.control.joint_target_q.assign(self.targets)

    def contacts(self):
        """Native CPU solver contacts at the actual integrated state, not a replay."""
        if self._contact_cache_time == self.elapsed:
            return self._contact_cache
        if self.device != 'cpu':
            raise ValueError('This prototype contact read is the tested native CPU contract')
        model, data, mj = self.solver.mj_model, self.solver.mj_data, self.mujoco
        mapping = self.solver.mjc_body_to_newton.numpy()[0]
        rows = []
        for index in range(data.ncon):
            contact = data.contact[index]
            a, b = (int(mapping[int(model.geom_bodyid[g])]) for g in contact.geom)
            force = np.zeros(6)
            mj.mj_contactForce(model, data, index, force)
            rows.append(dict(body_a=a, body_b=b,
                label_a=self.body_labels[a] if a >= 0 else 'world',
                label_b=self.body_labels[b] if b >= 0 else 'world',
                geom_names=[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, int(g)) for g in contact.geom],
                dist_m=float(contact.dist), position_m=contact.pos.tolist(),
                normal_world=contact.frame[:3].tolist(),
                force_contact=force.tolist()))
        self._contact_cache_time, self._contact_cache = self.elapsed, rows
        return rows

    def object_poses(self):
        poses = self.state.body_q.numpy()
        return {name: poses[indices[0]].tolist() for name, indices in self.object_bodies.items() if indices}

    def screw_states(self):
        return {screw['thread'].name: screw['thread'].snapshot() for screw in self.screws}

    def pour_states(self):
        return {pour['liquid'].name: pour['liquid'].snapshot() for pour in self.pours}

    def object_displacements(self):
        poses = self.state.body_q.numpy()
        return {name: max((float(np.linalg.norm(poses[i, :3] - self.initial_body_q[i, :3]))
                          for i in indices), default=0.) for name, indices in self.object_bodies.items()}

    def prepare_graphs(self):
        if self.device == 'cpu':
            return
        for _ in range(2):
            with self.wp.ScopedCapture(device=self.model.device) as capture:
                self.solver.step(self.state, self.next_state, self.control, None, self.dt)
            self.graphs[id(self.state)] = capture.graph
            self.state, self.next_state = self.next_state, self.state

    def reset(self):
        self.state.joint_q.assign(self.initial_q)
        self.state.joint_qd.assign(self.initial_qd)
        self.next_state.joint_q.assign(self.initial_q)
        self.next_state.joint_qd.assign(self.initial_qd)
        self.newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.elapsed = 0.
        self._contact_cache_time, self._contact_cache = None, None
        for screw in self.screws:
            screw['thread'].__init__(screw['thread'].params, screw['thread'].name)
        for pour in self.pours:
            pour['liquid'].__init__(pour['liquid'].params, pour['liquid'].name)

    def step(self, fields=None, support=True):
        q, qd = self.state.joint_q.numpy(), self.state.joint_qd.numpy()
        self.last_body_q_before, self.last_body_dq_before = self.bound.body_state(q, qd)
        self.state.clear_forces()
        self.effort.fill(0.)
        if fields is not None:
            raw = self.bound.body_pd_effort(q, qd, fields)
            self.last_body_effort = np.clip(raw, -self.bound.source.body_effort_limit,
                                            self.bound.source.body_effort_limit)
            self.effort[self.bound.body_qd_indices] = self.last_body_effort
        self.control.joint_f.assign(self.effort)
        self.body_force.fill(0.)
        if support:
            # Same elastic support law as the selected native simulation. Never fixes q. The band's frame is the
            # spawn frame unless a caller moves it (``support_frame`` = (Rotation, translation), the walking-task
            # policy evaluation's moving anchor).
            position = self.state.body_q.numpy()[self.support_body]
            velocity = self.state.body_qd.numpy()[self.support_body]
            from scipy.spatial.transform import Rotation
            frame_rotation, frame_translation = (getattr(self, 'support_frame', None)
                                                 or (self.spawn_rotation, self.spawn_translation))
            quat = (frame_rotation.inv() * Rotation.from_quat(position[3:7])).as_quat()
            if quat[3] < 0:
                quat *= -1
            angle = 2. * np.arctan2(np.linalg.norm(quat[:3]), quat[3])
            axis = quat[:3] / max(np.linalg.norm(quat[:3]), 1.e-12)
            support_point = frame_rotation.apply(np.asarray(self.native['ELASTIC_BAND_POINT'])
                + [0., 0., self.native['ELASTIC_BAND_LENGTH']]) + frame_translation
            self.body_force[self.support_body, :3] = (
                self.native['ELASTIC_BAND_KP_POS'] * (support_point - position[:3])
                - self.native['ELASTIC_BAND_KD_POS'] * velocity[:3])
            self.body_force[self.support_body, 3:] = (-self.native['ELASTIC_BAND_KP_ANG'] * angle * frame_rotation.apply(axis)
                                                   - self.native['ELASTIC_BAND_KD_ANG'] * velocity[3:])
        if self.screws:
            poses, velocities = self.state.body_q.numpy(), self.state.body_qd.numpy()
            for screw in self.screws:
                free = screw.get('receptacle_com') is not None
                self.body_force[screw['part']] += screw['thread'].wrench(
                    self.elapsed, poses[screw['part']], velocities[screw['part']], screw['com'],
                    poses[screw['receptacle']], velocities[screw['receptacle']] if free else None,
                    screw['receptacle_com'] if free else None).astype(np.float32)
                if free:
                    self.body_force[screw['receptacle']] += screw['thread'].reaction.astype(np.float32)
        if self.pours:
            poses, velocities = self.state.body_q.numpy(), self.state.body_qd.numpy()
            for pour in self.pours:
                on_source, on_target = pour['liquid'].step(
                    self.elapsed, self.dt, poses[pour['source']], velocities[pour['source']], pour['com'],
                    poses[pour['target']], pour['target_com'])
                self.body_force[pour['source']] += on_source.astype(np.float32)
                self.body_force[pour['target']] += on_target.astype(np.float32)
        # Optional explicit wrenches of a caller (world, at the body's centre of mass), e.g. the a14 evaluation's virtual
        # bulb fixture (h2_policy_planner_eval.py --bulb-fixture). None by default: behaviour unchanged.
        hooks = getattr(self, 'force_hooks', ())
        for hook in hooks:
            hook(self, self.body_force)
        if support or self.screws or self.pours or hooks:
            self.state.body_f.assign(self.body_force)
        if self.ratchets:
            from humanoid_newton.engine.ratchet_joint import ratchet_target
            q = self.state.joint_q.numpy()
            for r in self.ratchets:
                self.targets[r['q']] = ratchet_target(float(q[r['q']]), float(self.targets[r['q']]), r['ke'], r['slip'],
                                                      r['direction'], r['limit'])
            self.control.joint_target_q.assign(self.targets)
        if self.joint_behaviors is not None:
            self.joint_behaviors.apply(self.state)
        if self.graphs:
            self.wp.capture_launch(self.graphs[id(self.state)])
        else:
            self.solver.step(self.state, self.next_state, self.control, None, self.dt)
        self.state, self.next_state = self.next_state, self.state
        self.elapsed += self.dt
        if not np.isfinite(self.state.joint_q.numpy()).all():
            raise ValueError('Combined robot state became nonfinite')

    def summary(self):
        return dict(physics='Newton SolverMuJoCo', device=self.device, newton=self.newton.__version__,
                    solver_options_override=self.solver_options or None,
                    source_urdf_sha256=self.source_hash, body_joints=31, finger_joints=44,
                    joint_coordinates=self.model.joint_coord_count, joint_dofs=self.model.joint_dof_count,
                    body_mass_sum_kg=float(self.model.body_mass.numpy()[:self.robot_body_count].sum()),
                    scene_body_count=self.model.body_count - self.robot_body_count,
                    scene_mass_sum_kg=float(self.model.body_mass.numpy()[self.robot_body_count:].sum()),
                    experiment=self.experiment,
                    self_collisions=True, hand_parameters=self.hand,
                    support_body='torso_link',
                    contact_gap_m=0.,
                    tau_est_source='clipped requested body effort; not a solver force measurement',
                    hand_velocity_limit_enforced=False,
                    body_passive_parameters=self.passive_receipt,
                    max_open_finger_error_rad=(float(np.abs(self.bound.hand_state(self.state.joint_q.numpy())).max())
                        if not np.any(self.hand_target) else None),
                    max_hand_target_error_rad=float(np.abs(self.bound.hand_state(self.state.joint_q.numpy())
                                                          - self.hand_target).max()))


def check(args):
    sim = CombinedSimulation(args.frequency, args.device, experiment=load_experiment(args.experiment_config, args.layout))
    fields = np.zeros((31, 5))
    fields[:, 0] = sim.bound.source.default_body_position
    # Check the independent target partition and finite dynamics without a policy.
    samples = []
    for index in range(120):
        started = time.perf_counter()
        sim.step(fields, support=True)
        if index >= 20:
            samples.append((time.perf_counter() - started) * 1000.)
    report = dict(sim.summary(), completed=True, policy_initialized=False, gpu_initialized=False,
                  steps=120, mean_step_ms=float(np.mean(samples)), max_step_ms=float(np.max(samples)),
                  physics_frequency_hz=args.frequency, object_displacements_m=sim.object_displacements())
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'cpu_check.json', report)
    print(json.dumps(report, indent=2))
    return 0


def worker(args):
    report, records = dict(completed=False, policy_controls_fingers=False), []
    controls = []
    # Per 50 Hz record: the received and the applied LowCmd fields (direct arm override included) and the skill
    # status, the expert's actions for data collection (the 500 Hz trace keeps only the received fields).
    command_records, skill_records = [], []
    skill_status = '{}'

    bridge = planner = planning_pause = None
    timings = SectionTimings()
    status = StatusWriter()
    def interrupted(signum, frame):
        raise KeyboardInterrupt('The owned H2 simulation worker was terminated')
    previous_sigterm = signal.signal(signal.SIGTERM, interrupted)
    try:
        interfaces = sorted(name for _, name in socket.if_nameindex())
        if interfaces != ['lo']:
            print(f'[h2_sonic_sharpa_sim] notice: host network namespace {interfaces}; DDS stays on lo',
                  file=sys.stderr)
        sim = CombinedSimulation(args.frequency, args.device,
                                 experiment=load_experiment(args.experiment_config, args.layout))
        manipulation = server = None
        exercise_started = None
        if sim.experiment:
            write_json(args.output / 'experiment.json', sim.experiment)
            from h2_sharpa_skills import H2Manipulation
            if 'manipulation' in sim.experiment['config']:
                manipulation = H2Manipulation(sim, sim.experiment['config'])
            if 'skill_server' in sim.experiment['config']:
                # Agentic primitive controllers (h2_sharpa_skill_server); commands arrive in control.json.
                from h2_sharpa_skill_server import SkillServer, task_snapshot
                server = SkillServer(sim, sim.experiment['config'])
        source_hashes = source_fingerprints(args.experiment_config, args.layout)
        sys.path.insert(0, str(sim.trace / 'src'))
        sys.path.insert(0, str(sim.trace / 'third_party/unitree_sdk2_python'))
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from sim.realtime import RealtimeOverrun, RealtimePacer
        from scipy.spatial.transform import Rotation

        ChannelFactoryInitialize(args.domain, 'lo')
        low_state = unitree_hg_msg_dds__LowState_()
        publisher = ChannelPublisher('rt/lowstate', LowState_)
        publisher.Init()
        lock = threading.Lock()
        latest = {'fields': None, 'count': 0, 'time': None}

        def command(message):
            fields = np.asarray([[motor.q, motor.dq, motor.kp, motor.kd, motor.tau]
                                 for motor in message.motor_cmd[:31]])
            with lock:
                latest.update(fields=fields, count=latest['count'] + 1, time=time.monotonic())

        subscriber = ChannelSubscriber('rt/lowcmd', LowCmd_)
        subscriber.Init(command, 1)
        # Compile CPU kernels and serialize the IDL before the pacing epoch.
        for _ in range(10):
            sim.step(support=True)
        sim.prepare_graphs()
        sim.reset()
        low_state.serialize()
        setup_started = time.perf_counter()
        if manipulation and sim.experiment['config']['manipulation'].get('planner') == 'curobo':
            from h2_sharpa_planning import H2CuroboPlanner, PlanningPause, pinned_client_factory
            # Complete CPU imports/provider setup before advertising readiness.
            # Bind the sole pacer only after the runner starts physics below.
            planning_pause = PlanningPause(sim, None, publisher, low_state, args.output)
            options = {}
            if os.environ.get('HB_PLANNER_CPUS'):
                options['client_factory'] = pinned_client_factory(
                    {int(cpu) for cpu in os.environ['HB_PLANNER_CPUS'].split(',')})
            planner = H2CuroboPlanner(sim, sim.experiment['config'], args.output / 'curobo',
                planning_pause, cuda_visible_devices=os.environ.get('HB_PLANNER_CUDA_VISIBLE_DEVICES'),
                **options)
            # The worker imports torch/cuRobo while the robot is still supported.
            planner.start()
            manipulation.planner = planner
        report.update(sim.summary(), frequency_hz=args.frequency, max_allowed_lag_ms=sim.max_lag_s * 1000.,
                      prototype_source_sha256=source_hashes)
        read_every = max(1, round(args.frequency / 50))
        manipulation_stage = 'initializing'
        sampled_contacts = []
        maximum_displacements = {name: 0. for name in sim.object_bodies}
        report['realtime_overruns'] = overruns = []
        # The TRACE policy does not follow the arm reference: it holds the wrist
        # pitch near its default (tilt15_05: command -0.11 for 0.44, the hand
        # swept into the counter), keeps the elbow bent and leans the waist
        # back (overrun_01: elbow 1.07 for 0.78, waist pitch -0.08 for 0.36).
        # Listed joints follow the body reference directly, like the Sharpa
        # fingers; the policy keeps the legs and every unlisted joint.
        direct_joints = direct_reference = None
        if manipulation and sim.experiment['config']['manipulation'].get('direct_joints'):
            direct_names = sim.experiment['config']['manipulation']['direct_joints']
            direct_joints = np.array([sim.bound.source.body_names.index(name) for name in direct_names])
            report['direct_joints_dds'] = dict(zip(direct_names, direct_joints.tolist()))
        report['realtime_setup_before_epoch_ms'] = 1000. * (time.perf_counter()-setup_started)
        write_json(args.output / 'worker_ready.json', dict(sim.summary(), domain=args.domain,
                   frequency_hz=args.frequency, gpu_initialized=args.device != 'cpu',
                   realtime_setup_before_epoch_ms=report['realtime_setup_before_epoch_ms'],
                   prototype_source_sha256=source_hashes))
        deadline = time.monotonic() + 360.
        control = {}
        while not control.get('start'):
            if (args.output / 'control.json').exists():
                control = json.loads((args.output / 'control.json').read_text())
            if control.get('stop'):
                raise RuntimeError('Stopped before simulation start')
            if time.monotonic() > deadline:
                raise TimeoutError('Controller did not start the combined simulation')
            time.sleep(.02)
        # A full collection of the setup heap (~370k tracked objects) takes
        # ~34 ms on one core, beyond the realtime lag limit (wrist_01/03 stopped
        # on 20-25 ms steps). Collect it once here and exclude it afterwards.
        gc.collect()
        gc.freeze()
        sim.reset()
        # Move the large import/setup heap out of the cyclic collector: a full collection over it stalled the
        # paced loop for 0.3 s in the bulb run. Objects created per step are still collected.
        gc.collect()
        gc.freeze()
        pacer = RealtimePacer(sim.dt, max_lag_s=sim.max_lag_s)
        if planning_pause is not None:
            planning_pause.pacer = pacer
        max_sim_s = float(sim.experiment['config'].get('skill_server', {}).get('max_sim_s', 90.)) if sim.experiment else 90.
        for index in range(round(args.frequency * max_sim_s)):
            control_started = time.perf_counter()
            pause_before = planning_pause.total_wall_s if planning_pause is not None else 0.
            if index % read_every == 0:
                control = json.loads((args.output / 'control.json').read_text())
                manipulation_stage = control.get('phase', 'initializing')
                if server is not None:
                    result = server.update(control)
                    sim.set_hand_target(result['hand_target'])
                    manipulation_stage = f"{control.get('phase', 'initializing')}:{result['stage']}"
                    write_json(args.output / 'manipulation_reference.json', json_value({
                        'time_s': sim.elapsed, 'reference': result['reference'], 'stage': result['stage']}))
                    write_json(args.output / 'skill_status.json', json_value(dict(result['status'], time_s=sim.elapsed)))
                    skill_status = skill_status_json(result['status'])
                elif manipulation and control.get('manipulation'):
                    result = manipulation.update(control)
                    sim.set_hand_target(result['hand_target'])
                    if result.get('reference') is not None:
                        direct_reference = result['reference']
                    if direct_joints is not None and direct_reference is not None:
                        # The policy offsets its own targets against gravity;
                        # bare PD sagged (arm_03: waist 0.107, shoulder roll
                        # 0.045 rad, and the right thumb stayed on the hip).
                        direct_gravity = manipulation.body_gravity_torque()[direct_joints]
                    manipulation_stage = result['stage']
                    live_summary = {key: value for key, value in manipulation.summary().items()
                                    if key not in ('events', 'evidence', 'planner_events',
                                                   'clearance_staging_screen', 'preshape_screen')}
                    status.put(args.output / 'manipulation_reference.json', json_value({
                        'time_s': sim.elapsed, 'reference': result.get('reference'),
                        'stage': manipulation_stage, 'evidence': result.get('evidence', {}),
                        'summary': live_summary}))
                elif not control.get('manipulation'):
                    exercise = sim.experiment['config'].get('hand_exercise') if sim.experiment else None
                    if exercise and control.get('hand_exercise'):
                        if exercise_started is None:
                            exercise_started = sim.elapsed
                        hand_dofs = sim.bound.hand_qd_indices
                        sim.set_hand_target(exercise_hand_target(
                            sim.bound.source.hand_names, sim.model.joint_limit_lower.numpy()[hand_dofs],
                            sim.model.joint_limit_upper.numpy()[hand_dofs], exercise['keyframes'],
                            sim.elapsed - exercise_started))
                    else:
                        sim.set_hand_target(np.zeros(44))
            if control.get('stop'):
                report['completed'] = True
                break
            control_ended = time.perf_counter()
            pause_after = planning_pause.total_wall_s if planning_pause is not None else 0.
            timings.add('control_and_skill_active', max(0., control_ended-control_started-(pause_after-pause_before)), index+1)
            with lock:
                fields = latest['fields']
                command_time = latest['time']
                command_sequence = latest['count']
            if command_time is not None and time.monotonic() - command_time > .5:
                raise RuntimeError('Native body command became stale')
            applied = fields
            override = server.override() if server is not None else None
            if override is not None and fields is not None:
                # Direct arm joint references with gravity feed-forward; runtime gains, legs and waist unchanged.
                applied = fields.copy()
                # ``weight`` < 1 while an arm is handed back to SONIC: blend the direct reference into the runtime's.
                w = np.asarray(override.get('weight', np.ones(len(override['indices']))))
                idx = override['indices']
                applied[idx, 0] = w * override['q'] + (1. - w) * fields[idx, 0]
                applied[idx, 1] = w * override['dq'] + (1. - w) * fields[idx, 1]
                applied[idx, 4] = w * override['tau'] + (1. - w) * fields[idx, 4]
            if direct_joints is not None and direct_reference is not None and fields is not None:
                # Runtime gains stay; the listed targets come from the reference (on top of any arm override),
                # with the measured-pose gravity torque as feedforward.
                applied = applied.copy()
                applied[direct_joints, 0] = np.asarray(direct_reference['q'])[direct_joints]
                applied[direct_joints, 1] = np.asarray(direct_reference['dq'])[direct_joints]
                applied[direct_joints, 4] = direct_gravity
            sim.step(applied, support=not control.get('release', False))
            physics_ended = time.perf_counter()
            timings.add('physics_and_command_read', physics_ended-control_ended, index+1)
            q, qd = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
            controls.append((sim.elapsed, command_sequence,
                             time.monotonic() - command_time if command_time is not None else np.nan,
                             fields.copy() if fields is not None else np.full((31, 5), np.nan),
                             sim.last_body_q_before.copy(), sim.last_body_dq_before.copy(),
                             sim.last_body_effort.copy(), q.copy(), qd.copy()))
            pose = sim.state.body_q.numpy()[sim.root_body]
            angular_world = sim.state.body_qd.numpy()[sim.root_body, 3:]
            angular_local = Rotation.from_quat(pose[3:7]).inv().apply(angular_world)
            for joint in range(31):
                low_state.motor_state[joint].q = float(q[joint])
                low_state.motor_state[joint].dq = float(qd[joint])
                low_state.motor_state[joint].tau_est = float(sim.last_body_effort[joint])
            low_state.imu_state.quaternion[:] = [float(pose[6]), *map(float, pose[3:6])]
            low_state.imu_state.gyroscope[:] = list(map(float, angular_local))
            low_state.tick = round(sim.elapsed * 1000.)
            publisher.Write(low_state)
            publication_ended = time.perf_counter()
            timings.add('state_trace_and_lowstate_publication', publication_ended-physics_ended, index+1)
            if index % read_every == 0:
                records.append((sim.elapsed, sim.state.joint_q.numpy().copy(),
                                sim.state.joint_qd.numpy().copy(), not control.get('release', False),
                                sim.state.body_q.numpy().copy(), sim.hand_target.copy(), manipulation_stage,
                                json.dumps(sim.screw_states()), json.dumps(sim.pour_states())))
                command_records.append(np.stack([fields if fields is not None else np.full((31, 5), np.nan),
                                                 applied if applied is not None else np.full((31, 5), np.nan)]))
                skill_records.append(skill_status)
                if sim.experiment:
                    target = sim.experiment['config'].get('manipulation', {}).get('object')
                    relevant = set(sim.object_bodies.get(target, []))
                    for item in sim.experiment['config'].get('screw_threads', []):
                        relevant |= set(sim.object_bodies.get(item['part'], []))
                    for item in sim.experiment['config'].get('pour_liquids', []):
                        relevant |= set(sim.object_bodies.get(item['source'], []))
                    rows = [row for row in sim.contacts() if row['body_a'] in relevant or row['body_b'] in relevant
                            or ((0 <= row['body_a'] < sim.robot_body_count)
                                and (0 <= row['body_b'] < sim.robot_body_count))
                            or ((0 <= row['body_a'] < sim.robot_body_count)
                                != (0 <= row['body_b'] < sim.robot_body_count))]
                    # Serialized at once: hundreds of thousands of live contact dicts made one cyclic-GC pass stall
                    # the paced loop by 52 ms in the bulb run; strings are not tracked by the collector.
                    sampled_contacts.append(json.dumps(dict(time_s=sim.elapsed, stage=manipulation_stage, contacts=rows)))
                    for name, value in sim.object_displacements().items():
                        maximum_displacements[name] = max(maximum_displacements[name], value)
                    if server is not None:
                        measured = task_snapshot(sim, server)
                        measured.update(object_displacements_m=sim.object_displacements(), stage=manipulation_stage,
                                        max_object_displacements_m=maximum_displacements)
                        status.put(args.output / 'measured_state.json', json_value(measured))
                    else:
                        status.put(args.output / 'measured_state.json', dict(
                            time_s=sim.elapsed, root_pose_world=pose.tolist(),
                            body_q_dds=q.tolist(), body_dq_dds=qd.tolist(),
                            hand_q=sim.bound.hand_state(sim.state.joint_q.numpy()).tolist(),
                            object_displacements_m=sim.object_displacements(), stage=manipulation_stage))
            telemetry_ended = time.perf_counter()
            timings.add('telemetry_and_contact_recording', telemetry_ended-publication_ended, index+1)
            timings.add('active_step_work', max(0., telemetry_ended-control_started-(pause_after-pause_before)), index+1)
            try:
                pacer.finish_step()
            except RealtimeOverrun:
                # an overrun is a notice, not a stop. Shift the
                # epoch by the lag, as a planning pause does, so physics resumes
                # in step with the wall clock instead of racing to catch up. The
                # runtime itself tolerates 500 ms of LowState age.
                pacer.start += pacer.lag
                pacer.failure = None
                overruns.append(dict(physics_step=pacer.steps, sim_time_s=sim.elapsed, lag_ms=1000.*pacer.lag,
                    stage=manipulation_stage, step_section_ms=dict(
                        control_and_skill_active=1000.*max(0., control_ended-control_started-(pause_after-pause_before)),
                        physics_and_command_read=1000.*(physics_ended-control_ended),
                        state_trace_and_lowstate_publication=1000.*(publication_ended-physics_ended),
                        telemetry_and_contact_recording=1000.*(telemetry_ended-publication_ended))))
                print(f'[realtime notice] {overruns[-1]}; epoch shifted, simulation continues', flush=True)
            finally:
                timings.add('pacer_wait', time.perf_counter()-telemetry_ended, index+1)
        report.update(realtime=pacer.snapshot(), command_count=latest['count'],
                      max_open_finger_error_rad=sim.summary()['max_open_finger_error_rad'],
                      max_object_displacements_m=maximum_displacements)
        if manipulation:
            report['manipulation'] = json_value(manipulation.summary())
    except BaseException as error:
        report.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        if 'pacer' in locals():
            report['realtime'] = pacer.snapshot()
    finally:
        status_error = status.close()
        if status_error:
            report['status_writer_error'] = status_error
        report['wall_section_timings'] = dict(
            scope='Rolling wall-time sums/maxima only; explicit planning pauses excluded from active work; '
                  'pacer_wait includes intended sleep and scheduling delay. No clock or physics changes.',
            sections=timings.summary())
        if planner is not None:
            planner.close()
        if planning_pause is not None:
            report['planning_pause'] = planning_pause.summary()
            if 'realtime' in report:
                report['realtime']['wall_elapsed_including_planning_pauses_s'] = (
                    report['realtime']['wall_elapsed_s'] + planning_pause.total_wall_s)
                report['realtime']['continuous_realtime'] = not bool(planning_pause.records)
        if report.get('realtime_overruns') and 'realtime' in report:
            report['realtime']['continuous_realtime'] = False
        report['contact_evidence_sampling_hz'] = min(args.frequency, 50)
        report['contact_evidence_scope'] = 'Target, robot/world and robot self contacts at recorded 50 Hz states'
        if 'sampled_contacts' in locals() and sampled_contacts:
            with (args.output / 'object_contacts.jsonl').open('w') as stream:
                for sample in sampled_contacts:
                    stream.write(sample + '\n')
        if 'maximum_displacements' in locals():
            report['max_object_displacements_m'] = maximum_displacements
        if 'manipulation' in locals() and manipulation:
            report['manipulation'] = json_value(manipulation.summary())
        if 'server' in locals() and server is not None:
            report['skill_server'] = json_value(server.summary())
            report['screw_threads'] = {item['thread'].name: json_value(item['thread'].summary()) for item in sim.screws}
            if sim.pours:
                report['pour_liquids'] = {item['liquid'].name: json_value(item['liquid'].summary()) for item in sim.pours}
        if controls:
            np.savez_compressed(args.output / 'control_trace.npz',
                sim_time_s=np.asarray([row[0] for row in controls]),
                received_command_sequence=np.asarray([row[1] for row in controls]),
                command_age_s=np.asarray([row[2] for row in controls]),
                received_lowcmd_fields=np.asarray([row[3] for row in controls], dtype=np.float32),
                measured_q_before_rad=np.asarray([row[4] for row in controls], dtype=np.float32),
                measured_dq_before_rad_s=np.asarray([row[5] for row in controls], dtype=np.float32),
                applied_body_effort_nm=np.asarray([row[6] for row in controls], dtype=np.float32),
                measured_q_after_rad=np.asarray([row[7] for row in controls], dtype=np.float32),
                measured_dq_after_rad_s=np.asarray([row[8] for row in controls], dtype=np.float32),
                joint_names_dds=np.asarray(sim.bound.source.body_names),
                lowcmd_field_names=np.asarray(['q_rad', 'dq_rad_s', 'kp_nm_per_rad', 'kd_nm_s_per_rad', 'tau_nm']))
            report['control_trace'] = dict(file='control_trace.npz', samples=len(controls),
                sampling='Each physics step: the actual received LowCmd selected before integration, '
                         'measured pre/post state and clipped applied PD effort. Not policy predictions.',
                before_first_command='LowCmd fields and command age are NaN; sequence is zero.')
        if records:
            np.savez_compressed(args.output / 'combined_states.npz',
                                time=np.asarray([row[0] for row in records]),
                                q=np.asarray([row[1] for row in records]),
                                qd=np.asarray([row[2] for row in records]),
                                support=np.asarray([row[3] for row in records]),
                                body_q=np.asarray([row[4] for row in records]),
                                body_labels=np.asarray(sim.body_labels),
                                hand_target=np.asarray([row[5] for row in records]),
                                manipulation_stage=np.asarray([row[6] for row in records]),
                                screw_state_json=np.asarray([row[7] for row in records]),
                                pour_state_json=np.asarray([row[8] for row in records]),
                                lowcmd_received=np.asarray([row[0] for row in command_records], dtype=np.float32),
                                lowcmd_applied=np.asarray([row[1] for row in command_records], dtype=np.float32),
                                lowcmd_field_names=np.asarray(['q_rad', 'dq_rad_s', 'kp_nm_per_rad',
                                                               'kd_nm_s_per_rad', 'tau_nm']),
                                skill_status_json=np.asarray(skill_records), **state_layout(sim))
        write_json(args.output / 'worker_result.json', report)
        signal.signal(signal.SIGTERM, previous_sigterm)
    return 0 if report['completed'] else 1


def main():
    defaults = json.loads((ROOT / 'configs/examples/h2_sonic_sharpa.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--domain', type=int, default=226)
    parser.add_argument('--frequency', type=int, default=defaults['physics_frequency_hz'])
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--experiment-config', type=Path)
    parser.add_argument('--layout', type=Path, help='Sampled per-episode layout.json merged onto the experiment config')
    args = parser.parse_args()
    if args.layout is not None and args.experiment_config is None:
        parser.error('--layout needs --experiment-config')
    if args.frequency <= 0:
        parser.error('frequency must be positive')
    if args.check and args.device != 'cpu':
        parser.error('--check is CPU-only; GPU physics runs through the guarded experiment runner')
    if not args.check and args.device != 'cpu':
        sys.path.insert(0, str(ROOT / 'src'))
        from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
        if real_robot_block('h2_sonic_sharpa_worker'):
            return EXIT_REAL_ROBOT
    return check(args) if args.check else worker(args)


if __name__ == '__main__':
    raise SystemExit(main())
