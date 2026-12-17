"""Preflight or run an A20 generalization case."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

from basket_generalization import Generalization, case_seed, historical_score, inference_base
from basket_scene_lock import DEFAULT_LOCK, case_definition, input_problems, validate_renderer, verify_cases
from basket_policy_eval import FPS, INFERENCE_SEED, REPO, TASK, PolicyClient, rollout
from humanoid_newton.cli.hb import real_robot_block
from basket_generalization_report import check_policy_video
from humanoid_newton.collect.recorder import write_json
from humanoid_newton.env.registry import load_task_config, validate_task_config
from humanoid_newton.env.scene import resolve_scene
from humanoid_newton.runtime.project_catalog import asset_manifest
import policy_client

RELEASE_INPUTS = {
    'GR00TBasket': ('protocol.json', 'model.safetensors.index.json', 'model-00001-of-00002.safetensors',
                    'model-00002-of-00002.safetensors', 'processor_config.json', 'statistics.json'),
    'PsiZero': ('protocol.json', 'model.safetensors', 'clip_pooled_cache.pt', 'run_config.json',
                'dataset_statistics.json'),
    'ACT': ('protocol.json', 'config.json', 'model.pt'),
    'FMDiT': ('protocol.json', 'config.json', 'model.pt'),
    'Pi05Basket': ('protocol.json',),
    'B6ImageWAM': ('dataset_stats.json', 'training_config.yaml', 'protocol.json'),
}
SUPPORT_DIRS = {
    'GR00TBasket': ('groot_source', 'qwen_processor'),
    'PsiZero': ('psi_source', 'dependencies', 'qwen_processor'),
}


def load_json(path):
    return json.loads(path.read_text())


def missing_policy_inputs(name):
    cfg = policy_client.resolve_policy(name)
    family = cfg['policy_name']
    checkpoint = Path(cfg['checkpoint_path'])
    missing = policy_client.missing_files(cfg)
    support = [Path(cfg['config'][key]) for key in SUPPORT_DIRS.get(family, ())]
    filenames = RELEASE_INPUTS.get(family, ())
    if cfg['config'].get('psi_basket_release'):
        filenames = ('protocol.json', 'run_config.json', 'model.safetensors')
        support.append(Path(cfg['config']['psi_source']))
    files = [checkpoint / name for name in filenames]
    if family in SUPPORT_DIRS:
        files.append(Path(cfg['config']['qwen_processor']) / 'source_receipt.json')
    return sorted(set(missing + [str(path) for path in support if not path.is_dir()]
                      + [str(path) for path in files if not path.is_file()]))


def missing_case_inputs(plan, case, plan_path):
    if 'locked_starts' in plan:
        return input_problems(plan, REPO)
    required = [REPO / plan['base_state'] / name
                for name in ('metadata.json', 'frames.jsonl', 'states.jsonl')]
    basket = asset_manifest('object:project:wire_basket_wood_handle_001')['files']
    table = asset_manifest('object:project:eai_black_side_table_001')['files']
    required.extend(REPO / path for path in (basket['newton_usd'], basket['visual_usd'],
                                            table['usd'], table['basket_support_adapter_usd']))
    condition = case['condition']
    if condition == 'object_geometry':
        required.append(REPO / case['adapter_usd'])
    elif condition == 'initial_posture':
        path = plan_path.parent / plan['postures_file']
        required.append(path)
        if path.is_file():
            required.append(REPO / load_json(path)['model'])
    elif condition == 'cross_scene':
        sid = case['scene']
        required.append(plan_path.parent / plan['scene_definitions'][sid])
        required.append(REPO / f'cache/humanworld_scenes/usd/{sid}/collisions.usdc')  # collision source; splats from kosmo_assets
        assets = REPO / f'assets/scenes/project/humanworld_{sid}_a20_flat'
        required.extend(assets / name for name in ('visual.usda', 'collision.usdc', 'derivation.json'))
    elif condition == 'floor_texture':
        required.append(REPO / plan['conditions'][condition]['texture'])
    elif condition == 'distractors':
        for obj in plan['conditions'][condition]['fixed_objects']:
            required.append(REPO / asset_manifest(obj['asset_id'])['files']['usd'])
    return sorted(str(path) for path in required if not path.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=DEFAULT_LOCK,
                        help='Default: the 300 unique initial scenes')
    parser.add_argument('--case')
    parser.add_argument('--policy', help='Any registered checkpoint; conditions are model-independent')
    parser.add_argument('--seed', type=int, help='Scene seed from the case manifest')
    parser.add_argument('--list', action='store_true', help='Print eval_queue.py run rows')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true', help='Inventory inputs without launching a model')
    args = parser.parse_args()
    plan = load_json(args.plan)
    cases = {case['id']: case for case in plan['cases']}
    if args.case and args.case not in cases:
        parser.error(f'Unknown case {args.case} in {args.plan}')
    selected = [args.case] if args.case else list(cases)
    unique = plan.get('status') == 'unique_300_initial_scenes_locked'
    if unique:
        try:
            verify_cases(plan)
        except ValueError as error:
            parser.error(str(error))
    if args.seed is not None:
        selected = [key for key in selected if case_seed(cases[key]) == args.seed]
        if len(selected) != 1:
            parser.error('The scene seed must identify one case in the selection')
    if args.list:
        policy = args.policy or 'ACT/a20_b512_s4000'
        for key in selected:
            print(policy, case_seed(cases[key]), key)
        return
    if args.preflight:
        policies = [args.policy] if args.policy else plan['models']
        missing_policies = {name: missing_policy_inputs(name) for name in policies}
        notices = []
        if unique:
            problems = input_problems(plan, REPO, notices)
            if not problems:
                config = plan['locked_task_config']
                validate_task_config(config, TASK, source=str(args.plan))
                for key in selected:
                    profile, _ = resolve_scene(config, dict(scene_definition=case_definition(plan, cases[key]),
                                                            profile=plan['locked_profile']['id']))
                    if profile != plan['locked_profile']:
                        problems.append(f'{key}: resolved physics profile differs from the lock')
            report = dict(plan=str(args.plan), cases=dict(Counter(cases[key]['class'] for key in selected)),
                          missing_or_changed=problems, input_notices=notices, input_files=len(plan['input_sha256']),
                          policies=missing_policies)
        else:
            locked_missing = input_problems(plan, REPO) if 'locked_starts' in plan else None
            report = dict(plan=str(args.plan), cases={key: dict(spec=cases[key], implemented=True,
                          missing=locked_missing if locked_missing is not None else
                          missing_case_inputs(plan, cases[key], args.plan)) for key in selected},
                          policies=missing_policies)
        if args.output:
            write_json(args.output, report)
        else:
            print(json.dumps(report, indent=2))
        if unique and (problems or any(missing_policies.values())):
            raise SystemExit(1)
        return
    if not (len(selected) == 1 and args.policy and args.output):
        parser.error('Select a case by ID or scene seed and provide --policy and --output')
    spec = cases[selected[0]]
    seed = case_seed(spec)
    inference_seed = inference_base(spec, INFERENCE_SEED)
    missing = missing_policy_inputs(args.policy)
    if 'locked_starts' not in plan:
        missing += missing_case_inputs(plan, spec, args.plan)
    if missing:
        parser.error('Missing case or policy inputs: ' + ', '.join(missing))
    if real_robot_block('basket-generalization'):
        raise SystemExit(75)
    try:
        renderer = validate_renderer(plan)
        case = Generalization(spec['id'], seed, args.plan)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    task_config = case.configure(load_task_config(TASK))
    validate_task_config(task_config, TASK, source='generalization')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    budget = plan['time_budget_sim_seconds']
    report = dict(case=spec, policy=args.policy, task=TASK, seed=seed, budget_s=budget,
                  noise_seed_parts=['scene_seed' if unique else 'policy_seed', 'simulation_frame', 'view_index'])
    if renderer is not None:
        report['renderer'] = renderer
    try:
        with ExitStack() as stack:
            policy = PolicyClient(output, policy=args.policy, task=task_config['instruction'].strip())
            stack.callback(policy.close)
            report['policy_server'] = policy.report
            rollout(policy, output, seed, round(budget * FPS), stack, report, task_config,
                    generalization=case, inference_seed=inference_seed)
        report['video'] = check_policy_video(output, report['frames'], round(budget * FPS))
        report.update(historical_score(report, load_json(output / 'basket_contact_trace.json')))
        if unique and report.get('grey_frames'):
            report.update(invalid=True, success=None, invalid_reason='OVRTX background-grey policy frames')
    except Exception as error:
        report.update(error=f'{type(error).__name__}: {error}', invalid=True)
        raise
    finally:
        write_json(output / 'policy_result.json', report)


if __name__ == '__main__':
    main()
