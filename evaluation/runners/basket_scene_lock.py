"""Verify the authored A20 initial scenes and their local dependencies on the CPU."""
import argparse
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

from generalization_cases import case_appearance, validate_cases


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / 'configs/examples/basket_generalization_300_unique_scene_lock.json'


def case_start(plan, row):
    start = deepcopy(plan['locked_starts'][row['locked_start']])
    for field, pose in (('robot_xy_m', 'robot_joint_q'), ('basket_xy_m', 'basket_pose_xyz_xyzw')):
        if field in row:
            start[pose][:2] = row[field]
    if 'robot_quat_xyzw' in row:
        start['robot_joint_q'][3:7] = row['robot_quat_xyzw']
    return start


def case_definition(plan, row):
    scene = plan['locked_starts'][row['locked_start']]['scene']
    definition = deepcopy(plan['locked_scenes'][scene])
    if row['condition'] == 'distractors' and 'appearance' in row:
        previous = {item['name'] for item in plan['conditions']['distractors']['fixed_objects']}
        fixed = [item for item in definition['fixed_objects'] if item['name'] not in previous]
        definition['fixed_objects'] = fixed + deepcopy(case_appearance(plan, row)['fixed_objects'])
    if row['condition'] == 'object_geometry':
        basket = next(obj for obj in definition['instances'] if obj['name'] == 'basket')
        basket['adapter_usd'] = row['adapter_usd']
    return definition


def verify_cases(plan):
    def setting(row):
        start = case_start(plan, row)
        physical = {name: start[name] for name in ('robot_joint_q', 'basket_pose_xyz_xyzw', 'articulation_q', 'scene')}
        return physical, row.get('adapter_usd'), case_appearance(plan, row)

    validate_cases(plan['cases'], seed_key='scene_seed', setting=setting)


def input_problems(plan, root=ROOT, notices=None):
    """Return the failed inputs; JSON inputs are compared by content (see ``locked_inputs``).

    Notices about JSON inputs that differ only by formatting or additions go to
    ``notices`` when a list is given, otherwise to stderr.
    """
    from humanoid_newton.runtime.locked_inputs import compare_input
    from humanoid_newton.runtime.project_catalog import asset_manifest

    failures = []
    for asset, fields in plan['asset_bindings'].items():
        try:
            manifest = asset_manifest(asset, repo_root=root)['files']
        except (FileNotFoundError, KeyError):
            failures.append(f'Missing registered asset: {asset}')
            continue
        for key, path in fields.items():
            if manifest.get(key) != path:
                failures.append(f'{asset}.{key}: expected {path}, got {manifest.get(key)}')
    for relative_path, expected in plan['input_sha256'].items():
        problem, notice = compare_input(root / relative_path, expected, root)
        if problem:
            detail = problem.partition(': ')[2]
            failures.append(f'{relative_path}: {detail}' if detail else relative_path)
        elif notice and notices is None:
            print(f'notice: {notice}', file=sys.stderr)
        elif notice:
            notices.append(notice)
    return failures


def verify_inputs(plan):
    """Raise on changed or missing inputs; return the notices about JSON inputs."""
    if plan.get('status') == 'unique_300_initial_scenes_locked':
        verify_cases(plan)
    notices = []
    failures = input_problems(plan, notices=notices)
    if failures:
        raise ValueError('Changed or missing initial-scene inputs:\n' + '\n'.join(failures))
    for notice in notices:
        print(f'notice: {notice}', file=sys.stderr)
    return notices


def validate_renderer(plan):
    expected = plan.get('renderer')
    if expected is None:
        return None
    try:
        installed = {package: version(package) for package in expected}
    except PackageNotFoundError as error:
        raise ValueError(f'Missing locked renderer package: {error.name}') from error
    if installed != expected:
        raise ValueError(f'Renderer {installed} differs from {expected}')
    return installed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=DEFAULT_LOCK)
    plan = json.loads(parser.parse_args().plan.read_text())
    verify_inputs(plan)
    print(f"Verified {len(plan['input_sha256'])} inputs for {len(plan['cases'])} locked starts.")
    if plan['pending_cases']:
        print(f"Pending starts: {len(plan['pending_cases'])}.")


if __name__ == '__main__':
    main()
