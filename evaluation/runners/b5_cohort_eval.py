"""Preflight and run the fixed B5 plain and generalization cohorts."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import fcntl
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

import numpy as np
import yaml

import b5_policy_eval
from basket_generalization import GeneralizationCameras, ROOT, cross_scene_lock_path, digest
from generalization_cases import COUNTS as GENERALIZATION_COUNTS, case_appearance, validate_cases
from humanoid_newton.env.registry import compose_task_scene, layout_task, validate_task_config
from humanoid_newton.runtime.locked_inputs import compare_input
from humanoid_newton.runtime.project_catalog import asset_file
from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
from policy_client import missing_files, resolve_policy

LOCK = ROOT / 'configs/examples/b5_policy_evaluation'
BASE_TASK = LOCK / 'base_task.yaml'
CHAIR_ROOT = '/World/envs/env_0/objects/push_chair/Base'
COUNTS = {'plain': 50, **GENERALIZATION_COUNTS}


def read(path):
    return json.loads(path.read_text())


def verify_files(files, base=ROOT, notices=None):
    """Return the failed inputs; JSON inputs are compared by content (see ``locked_inputs``)."""
    issues = []
    for name, expected in files.items():
        path = base / name
        problem, notice = compare_input(path, expected, ROOT)
        if problem == 'missing':
            issues.append(f'missing {path.relative_to(ROOT)}')
        elif problem:
            detail = problem.partition(': ')[2]
            issues.append(f'changed {path.relative_to(ROOT)}' + (f': {detail}' if detail else ''))
        elif notice and notices is not None:
            notices.append(notice)
        elif notice:
            print(f'notice: {notice}', file=sys.stderr)
    return issues


def renderer_versions(packages):
    installed = {}
    for package in packages:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
    return installed


def case_config(base, row, start, spec):
    task = deepcopy(base)
    layout = task['layout']
    chair = next(item for item in layout['add_instances'] if item['name'] == task['expert']['object'])
    if row['group'] == 'plain':
        layout['robot_start'] = row['robot_start']
        chair.update(position_m=row['chair_position_m'], rotation_deg=row['chair_rotation_deg'])
    if 'fixed_objects' in spec:
        layout['add_fixed_objects'].extend(deepcopy(spec['fixed_objects']))
    if 'adapter_usd' in start:
        chair['adapter_usd'] = start['adapter_usd']
    if 'height_offset_m' in start:
        scale = start['scale']
        shift = [0., 0., start['height_offset_m']]
        for grip in task['expert']['grips'].values():
            for key in ('center_m', 'hand_position_m'):
                grip[key] = (scale * np.asarray(grip[key]) + shift).tolist()
            grip['half_m'] = (scale * np.asarray(grip['half_m'])).tolist()
    return task


def case_start(plan, row):
    base = {name: row[name] for name in ('robot_xy_m', 'chair_xy_m', 'robot_quat_xyzw', 'chair_quat_xyzw')
            if name in row}
    return {**base, **plan['starts'][row['start']]}


def case_setting(plan, row):
    start = case_start(plan, row)
    geometry = {key: start[key] for key in ('scene', 'robot_xy_m', 'chair_xy_m', 'robot_quat_xyzw',
                                          'chair_quat_xyzw', 'joints', 'scale', 'height_offset_m') if key in start}
    return geometry, case_appearance(plan, row)


class FrozenStart:
    """Restore the recorded B5 policy boundary with the selected case changes."""

    def __init__(self, row, start, spec, snapshot):
        self.row, self.start, self.spec = row, start, spec
        self.initialization_seed, self.snapshot = row['scene_seed'], snapshot

    def run_options(self, task):
        if 'scene' not in self.start:
            return {}
        scene = read(ROOT / self.start['scene'])
        for field in ('background_field', 'collision_field'):
            asset_file(scene['background_asset'], scene[field])
        return dict(scene_definition=apply_task_scene_layout(scene, layout_task({**task, 'scene': scene['id']})))

    def initial_token(self):
        return np.asarray(self.snapshot['token'], np.float32)

    def restore(self, env, report):
        scene = env.scene
        layout_q = scene.host('joint_q')
        q = np.asarray(self.snapshot['joint_q'], np.float32)
        labels = self.snapshot['body_labels']
        cross_scene = 'scene' in self.start
        if cross_scene:
            q = q[:83]
        chair_body = scene.body_index(CHAIR_ROOT)
        chair_q = int(scene._q_start[scene._free[chair_body]])
        if q.shape != layout_q.shape or chair_q != 60:
            raise ValueError('Native coordinates differ from the locked B5 start')
        if not cross_scene and [label for label in scene.labels if label in labels] != labels:
            raise ValueError('Native body ordering differs from the locked B5 start')
        if 'robot_xy_m' in self.start:
            q[:2] = self.start['robot_xy_m']
        if 'chair_xy_m' in self.start:
            q[chair_q:chair_q + 2] = self.start['chair_xy_m']
        if 'robot_quat_xyzw' in self.start:
            q[3:7] = self.start['robot_quat_xyzw']
        if 'chair_quat_xyzw' in self.start:
            q[chair_q + 3:chair_q + 7] = self.start['chair_quat_xyzw']
        for name, joint in self.start.get('joints', {}).items():
            index = scene.joint_q_index(name)
            if index != joint['q_index']:
                raise ValueError(f'Native joint index changed for {name}')
            q[index] = joint['radians']
        if 'scale' in self.start:
            scale = self.start['scale']
            q[chair_q + 2] *= scale
            frame = self.start.get('task_frame_in_grasp_body')
            if frame is not None:
                env._chair_frame = deepcopy(frame)
            else:
                env._chair_frame = deepcopy(env._chair_frame)
                offset = np.asarray(env._chair_frame['position_m']) * scale
                env._chair_frame['position_m'] = offset.tolist()

        scene.write_joint_state(q)
        env.robot.reseed(preserve_hands=True)
        env.robot._hand_state = None  # Frame zero must sample restored finger coordinates.
        if not np.array_equal(scene.host('joint_q'), q) or np.any(scene.host('joint_qd')):
            raise ValueError('The locked joint state did not reach the policy boundary')
        poses = scene.body_q()
        if cross_scene:
            base_poses = self.snapshot.get('fixed_body_q')
            if base_poses is None:
                base_poses = dict(zip(labels, self.snapshot['body_q'], strict=True))
            for index, name in enumerate(scene.labels):
                if name not in labels:
                    raise ValueError(f'Unexpected body in HumanWorld: {name}')
                if '/g1/' not in name and index not in env._chair_bodies:
                    if name not in base_poses or not np.allclose(poses[index], base_poses[name], atol=2e-6, rtol=0):
                        raise ValueError(f'Fixture pose differs in HumanWorld: {name}')
        report['generalization'] = dict(case=self.row, start=self.start, condition=self.spec,
                                        initialization_seed=self.initialization_seed, scene_id=scene.definition['id'],
                                        zero_initial_velocities=True)

    def camera_kwargs(self, init):
        if self.row['group'] != 'A':
            return {}
        init.update(case=self.row, spec=self.spec)
        return dict(camera_class=GeneralizationCameras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', help='A case ID such as s101, A001 or E001')
    parser.add_argument('--cohort', choices=('plain', 'generalization'), help='Filter listing or preflight')
    parser.add_argument('--list', action='store_true', help='Print eval_queue.py run rows')
    parser.add_argument('--preflight', action='store_true', help='Verify inputs and compose selected cases on CPU')
    parser.add_argument('--scene-only', action='store_true', help='Preflight the scene without requiring a checkpoint')
    parser.add_argument('--plan', type=Path, default=LOCK / 'generalization.json',
                        help='Select a frozen B5 generalization plan')
    parser.add_argument('--policy', help='Registered checkpoint. Defaults to the pinned B5 ACT checkpoint')
    parser.add_argument('--seed', type=int, help='Scene seed, checked against the case manifest')
    parser.add_argument('--output', type=Path, help='Fresh rollout output directory')
    args = parser.parse_args()
    if args.scene_only and not args.preflight:
        parser.error('--scene-only requires --preflight')

    inputs = read(LOCK / 'inputs.json')
    plan = read(args.plan)
    if plan.get('schema_version') != 1 or plan.get('task') != 'b5':
        parser.error('Expected a B5 generalization plan')
    try:
        validate_cases(plan['cases'], seed_key='scene_seed', setting=lambda row: case_setting(plan, row))
    except ValueError as error:
        parser.error(str(error))
    cases = [{**row, 'group': 'plain'} for row in read(LOCK / 'plain.json')['cases']] + plan['cases']
    ids = {row['id']: row for row in cases}
    if len(ids) != len(cases) or Counter(row['group'] for row in cases) != COUNTS:
        parser.error('The locked case allocation has changed')
    if args.case and args.case not in ids:
        parser.error(f'Unknown locked case {args.case}')
    selected = [ids[args.case]] if args.case else cases
    if args.cohort:
        selected = [row for row in selected if (row['group'] == 'plain') == (args.cohort == 'plain')]
    if args.seed is not None:
        selected = [row for row in selected if row['scene_seed'] == args.seed]
        if len(selected) != 1:
            parser.error('The scene seed must identify one case in the selection')
    if not selected:
        parser.error('The selected case is outside this cohort')
    policy = args.policy or inputs['checkpoint']['policy']
    if args.list:
        for row in selected:
            print(policy, row['scene_seed'], row['id'])
        return
    if not args.preflight and not (len(selected) == 1 and args.output):
        parser.error('Choose --list, --preflight, or select a case by ID or scene seed and provide --output')

    needed = {'common'}
    for row in selected:
        start = row.get('start')
        needed.add(start if row['group'] == 'E' else 'eai')
        needed.update(key for key in (start, row.get('condition')) if key in inputs['files'])
    hashes = {path: sha for key in sorted(needed) for path, sha in inputs['files'][key].items()}
    snapshot_path = LOCK / 'initial_s101.json'
    if 'initial_snapshot' in plan and any(row['group'] != 'plain' for row in selected):
        snapshot_path = ROOT / plan['initial_snapshot']
        extra_paths = {plan['initial_snapshot']}
        for row in selected:
            start = plan['starts'].get(row.get('start'), {})
            if 'adapter_usd' in start:
                extra_paths.add(start['adapter_usd'])
        for path in sorted(extra_paths):
            if path not in plan['input_sha256']:
                parser.error(f'No checksum in the selected plan for {path}')
            hashes[path] = plan['input_sha256'][path]
    notices = []
    issues = verify_files(hashes, notices=notices)
    for notice in notices:
        print(f'notice: {notice}', file=sys.stderr)
    cfg = None
    if not args.scene_only:
        cfg = resolve_policy(policy)
        issues += [f'missing policy input {path}' for path in missing_files(cfg)]
        if cfg['name'] == inputs['checkpoint']['policy']:
            issues += verify_files(inputs['checkpoint']['sha256'], ROOT / cfg['checkpoint_path'])
    if (b5_policy_eval.FPS, b5_policy_eval.REPLAN) != (inputs['fps'], inputs['replan_frames']):
        issues.append('B5 policy timing differs from the lock')
    renderer = renderer_versions(inputs['renderer'])
    if not args.preflight and renderer != inputs['renderer']:
        issues.append(f'renderer {renderer} differs from {inputs["renderer"]}')
    if issues:
        parser.error('\n'.join(issues))

    base = yaml.safe_load(BASE_TASK.read_text())
    snapshot = read(snapshot_path)
    prepared = []
    for row in selected:
        start = case_start(plan, row) if row['group'] != 'plain' else {}
        spec = case_appearance(plan, row) if row['group'] != 'plain' else {}
        task = case_config(base, row, start, spec)
        validate_task_config(task, 'b5', source=str(BASE_TASK))
        frozen = None
        if row['group'] != 'plain':
            frozen = FrozenStart(row, start, spec, snapshot)
            token = frozen.initial_token()
            if token.shape != (64,) or not np.isfinite(token).all():
                raise ValueError('Invalid locked SONIC token')
        if frozen is not None and row['group'] == 'E':
            frozen.run_options(task)
        else:
            compose_task_scene(task)
        prepared.append((row, task, frozen))

    if args.preflight:
        print(json.dumps(dict(task='b5', policy=None if cfg is None else cfg['name'],
                              cases=dict(Counter(row['group'] for row in selected)),
                              input_files=len(hashes), input_notices=notices, renderer=renderer,
                              renderer_matches_lock=renderer == inputs['renderer']), indent=2))
        return

    row, task, frozen = prepared[0]
    provenance = dict(cohort='plain' if frozen is None else 'generalization', locked_case=row,
                      inputs_sha256=digest(LOCK / 'inputs.json'), cohort_runner_sha256=digest(__file__),
                      renderer=renderer)
    if frozen is not None:
        provenance['generalization_plan_sha256'] = digest(args.plan)
    if notices:
        provenance['input_notices'] = notices
    if cfg['name'] == inputs['checkpoint']['policy']:
        provenance['checkpoint_sha256'] = inputs['checkpoint']['sha256']
    argv = ['--task-config', str(BASE_TASK), '--policy', cfg['name'], '--seed', str(row['scene_seed']),
            '--output', str(args.output), '--budget-s', str(inputs['budget_s']), '--sonic-startup-timeout-s', '300']
    # Large HumanWorld scenes share the existing per-GPU exclusion with A20.
    with (cross_scene_lock_path().open('a+') if row['group'] == 'E' else nullcontext()) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        b5_policy_eval.main(argv, generalization=frozen, task_override=task, provenance=provenance)


if __name__ == '__main__':
    main()
