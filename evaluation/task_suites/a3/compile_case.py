"""Compile the A3 case archives from the task configuration (configs/tasks/a3.yaml).

Each case's scene is the shared initial scene (configs/tasks/eai_kitchen_initial_scene.yaml, pinned on the Hub) with
the task's overrides; the recorded start is the configuration's initial_state. Each case then applies its seed, robot
offset and condition on top. ``--source`` replaces the recorded start with a local
archive of the same format. Scene-transfer cases require their corresponding scene assets at evaluation time.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

from .a3_cases import case_for_id
from .. import task_config
from ..prepare_runs import select_cases
from .case_inputs import case_paths
from ..a7.scene_cases import prepare_neutral
from ..room_layouts import install_room, is_rebuilt


def transform(execution, neutral, case):
    execution, neutral = copy.deepcopy(execution), copy.deepcopy(neutral)
    randomization = execution['collection_randomization']
    nominal = randomization['nominal_world_pose']
    if len(nominal) != 6:
        raise ValueError('expected six-component nominal world pose')
    offset = case['robot_offset']
    randomization.update(seed=case['scene_seed'], offset_x_m=offset['x_m'],
                         offset_y_m=offset['y_m'], offset_yaw_deg=offset['yaw_deg'])
    pose = execution['actual_initial_scene']['robot_initial_pose']
    pose['position'] = [nominal[0] + offset['x_m'], nominal[1] + offset['y_m'], nominal[2]]
    pose['rotation_deg'] = [nominal[3], nominal[4], nominal[5] + offset['yaw_deg']]
    variant = case['variant']
    if is_rebuilt(case):
        scene = execution['actual_initial_scene']
        matches = [item for item in scene['fixed_objects'] if item['name'] == 'refrigerator']
        if len(matches) != 1:
            raise ValueError('expected exactly one refrigerator')
        install_room('A3', scene, case, matches[0])
    if variant['kind'] == 'whole_fridge_transform':
        matches = [o for o in execution['actual_initial_scene']['fixed_objects'] if o['name'] == 'refrigerator']
        if len(matches) != 1:
            raise ValueError('expected exactly one refrigerator')
        fridge = matches[0]
        fridge['position_m'][1] += variant.get('y_m', 0.)
        fridge['rotation_deg'][2] += variant.get('yaw_deg', 0.)
    # Preserve the recorded planner reference (17 interleaved or 29 MJCF joints),
    # while applying the same randomized root and optional arm offsets as A7.
    return prepare_neutral(execution, neutral, case)


def compile_case(source: Path, destination: Path, case: dict, config: dict | None = None, config_sha256: str | None = None,
                 shared_scene: dict | None = None):
    if destination.exists() or destination.with_suffix('.json').exists():
        raise FileExistsError('refusing to replace an existing input or receipt')
    with tarfile.open(source, 'r:gz') as archive:
        execution = json.load(archive.extractfile('source/execution.json'))
        neutral = json.loads(next(archive.extractfile('source/controls.jsonl')))
        flow = archive.extractfile('source/flow_config.json').read()
    if config is not None:
        execution = task_config.apply_layout(execution, config, shared_scene)
    execution, neutral = transform(execution, neutral, case)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as output, gzip.GzipFile(fileobj=output, filename='', mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as archive:
            for name, data in (('execution.json', json.dumps(execution).encode()),
                               ('controls.jsonl', (json.dumps(neutral) + '\n').encode()),
                               ('flow_config.json', flow)):
                member = tarfile.TarInfo('source/' + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    receipt = {'case_id': case['case_id'], 'scene_seed': case['scene_seed'],
               'archive_sha256': digest, 'variant': case['variant']}
    if config_sha256 is not None:
        receipt['task_config_sha256'] = config_sha256
    with destination.with_suffix('.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-config', type=Path, help='A3 task configuration (default configs/tasks/a3.yaml)')
    parser.add_argument('--source', type=Path,
                        help="local recorded-start archive instead of the configuration's initial_state")
    parser.add_argument('--output', type=Path, help='destination .tar.gz for one case')
    parser.add_argument('--output-dir', type=Path, help='destination directory for a suite')
    parser.add_argument('--category', choices=('A', 'B', 'C', 'D', 'E'),
                        help='prepare only this generalization category')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--case-id')
    selection.add_argument('--suite', choices=('ordinary', 'generalization', 'all'))
    args = parser.parse_args()
    config = task_config.load('A3', args.task_config)
    digest = task_config.sha256('A3', args.task_config)
    source = args.source if args.source is not None else task_config.initial_state(config)
    shared = task_config.initial_scene(config)
    if args.case_id:
        if args.category is not None:
            parser.error('--category requires --suite generalization')
        if args.output is None or args.output_dir is not None:
            parser.error('--case-id requires --output')
        print(json.dumps(compile_case(source, args.output, case_for_id(args.case_id), config, digest, shared)))
    else:
        if args.output_dir is None or args.output is not None:
            parser.error('--suite requires --output-dir')
        if args.category and args.suite != 'generalization':
            parser.error('--category requires --suite generalization')
        cases = select_cases('A3', args.suite, args.category)
        for case in cases:
            archive, _ = case_paths(args.output_dir, case['case_id'])
            print(json.dumps(compile_case(source, archive, case, config, digest, shared)), flush=True)


if __name__ == '__main__':
    main()
