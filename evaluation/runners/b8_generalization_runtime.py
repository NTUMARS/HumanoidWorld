"""Materialize and load B8 evaluation cases without changing the task's scoring."""
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import yaml

from b8_initial_states import digest
from humanoid_newton.env.scene import free_joint_q
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file
from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def scale_tool(task, effects, factor, path):
    """Create a bottom-anchored adapter for the registered rigid wiping block."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    tool, = (item for item in task['layout']['add_instances'] if item['name'] == effects['tool'])
    source = asset_file(tool['asset_id'], 'newton_usd')
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/wood_brick').GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(os.path.relpath(source, path.parent))
    box = stage.GetPrimAtPath('/wood_brick/box')
    translate = box.GetAttribute('xformOp:translate')
    scale = box.GetAttribute('xformOp:scale')
    translate.Set(Gf.Vec3d(*(float(v)*factor for v in translate.Get())))
    scale.Set(Gf.Vec3f(*(float(v)*factor for v in scale.Get())))
    mass = UsdPhysics.MassAPI(root)
    center, inertia = mass.GetCenterOfMassAttr(), mass.GetDiagonalInertiaAttr()
    center.Set(Gf.Vec3f(*(float(v)*factor for v in center.Get())))
    inertia.Set(Gf.Vec3f(*(float(v)*factor**2 for v in inertia.Get())))
    stage.GetRootLayer().Save()
    tool['adapter_usd'] = path.relative_to(REPO_ROOT).as_posix()
    effects['tool_size_m'] = (np.asarray(effects['tool_size_m'])*factor).tolist()
    for key in ('corner_radius_m', 'grip_indent_radius_m', 'grip_indent_max_m'):
        effects[key] *= factor


def cross_scene(room, source, task):
    """Use the leveled room background, composing only the case's own B8 layout."""
    fields = ('schema_version', 'compiler', 'background_asset', 'background_field',
              'collision_field', 'light_intensity', 'asset_lights_enabled', 'robot_initial_pose')
    scene = {key: deepcopy(source[key]) for key in fields}
    scene['id'] = f'humanworld_{room}_b8'
    scene['coordinate_policy'] = 'Leveled HumanWorld room with the B8 table at the shared destination anchor'
    return apply_task_scene_layout(scene, {'id': task['id'], 'scene_layouts': {scene['id']: task['layout']}})


class RuntimeInputs:
    def __init__(self, plan):
        settings = plan['runtime']
        self.distractors = settings['distractors']
        inputs = {key: REPO_ROOT / settings[key] for key in ('visual_presets', 'postures')}
        rooms = {room: REPO_ROOT / path for room, path in settings['room_sources'].items()}
        self.rooms = {room: read_json(path) for room, path in rooms.items()}
        self.presets = read_json(inputs['visual_presets'])['conditions']
        snapshot = read_json(inputs['postures'])
        model = asset_file('robot:g1', 'inspire_controller_mjcf')
        if snapshot['task'] != 'b8' or digest(model) != snapshot['robot_mjcf_sha256']:
            raise ValueError('The B8 posture starts require the approved registered G1 MJCF')
        self.postures = {row['id']: dict(row, joint_names=snapshot['joint_names']) for row in snapshot['cases']}
        source_tool = asset_file('object:project:wood_brick_proxy_large_001', 'newton_usd')
        self.input_hashes = {path.relative_to(REPO_ROOT).as_posix(): digest(path)
                             for path in (*inputs.values(), *rooms.values(), model, source_tool,
                                          Path(__file__).resolve())}

    def prepare_case(self, case, task, effects, folder):
        group = case['group']
        if group == 'A':
            condition = case['condition']
            case['appearance'] = deepcopy(self.presets.get(condition, {}))
            if condition == 'distractors':
                task['layout']['add_fixed_objects'].extend(deepcopy(self.distractors))
        elif group == 'C':
            path = folder/'tool.usda'
            scale_tool(task, effects, case['tool_scale'], path)
            case['tool_adapter'] = str(path.relative_to(folder.parent))
        elif group == 'D':
            posture = self.postures[case['id']]
            if posture['scene_seed'] != case['scene_seed'] or posture['root_xyz_wxyz'][:2] != case['world_xy_m']['robot']:
                raise ValueError(f'{case["id"]} differs from the approved tabletop start')
            path = folder/'posture.json'
            write_json(path, posture)
            case['posture'] = str(path.relative_to(folder.parent))
        elif group == 'E':
            path = folder/'scene.json'
            write_json(path, cross_scene(case['room'], self.rooms[case['room']], task))
            case['scene_definition'] = str(path.relative_to(folder.parent))


def read_runtime_case(manifest_path, case_id, seed):
    manifest = read_json(manifest_path)
    if manifest['task'] != 'b8' or not manifest.get('runtime_prepared'):
        raise ValueError('Expected a B8 manifest prepared with --runtime')
    case = next((row for row in manifest['cases'] if row['id'] == case_id), None)
    if case is None or case['policy_seed'] != seed:
        raise ValueError('Expected a listed B8 case and its matching seed')
    for relative, expected in case['files_sha256'].items():
        if digest(manifest_path.parent / case[relative]) != expected:
            raise ValueError(f'{case_id} input has changed: {relative}')
    physical_asset = {
        'C': ('object:project:wood_brick_proxy_large_001', 'newton_usd'),
        'D': ('robot:g1', 'inspire_controller_mjcf'),
    }.get(case['group'])
    if physical_asset:
        source = asset_file(*physical_asset)
        if digest(source) != manifest['source_sha256'][source.relative_to(REPO_ROOT).as_posix()]:
            raise ValueError(f'{case_id} registered geometry source has changed')
    if case['condition'] == 'floor_texture':
        spec = case['appearance']
        if digest(REPO_ROOT/spec['texture']) != spec['texture_sha256']:
            raise ValueError('B8 requires the frozen A20 wood floor texture')
    return case


def read_runtime_inputs(manifest_path, case):
    parent = manifest_path.parent
    task = yaml.safe_load((parent/case['task_config']).read_text())
    effects = read_json(parent/case['effects_config'])
    extra = {}
    for key in ('posture', 'scene_definition'):
        if key in case:
            extra[key] = read_json(parent/case[key])
    return task, effects, extra


def restore_posture(env, posture):
    """Apply the screened open-hand snapshot once after warm-up, before frame zero."""
    scene, robot = env.scene, env.robot
    position = posture['root_xyz_wxyz']
    root = scene.body_index('g1/pelvis')
    joint = scene._free[root]
    start = int(scene._q_start[joint])
    q = scene.host('joint_q').copy()
    world = np.asarray(position)[[0, 1, 2, 4, 5, 6, 3]]
    q[start:start+7] = free_joint_q(world, scene._x_p[joint], scene._x_c[joint])
    indices = [scene.joint_q_index('g1/'+name) for name in posture['joint_names']]
    q[indices] = posture['joint_positions_rad']
    scene.write_joint_state(q)
    robot.obs = robot.view.prepare_obs()
    robot._hand_state = None
    np.testing.assert_allclose(scene.host('joint_q'), q, rtol=0., atol=1e-6)
