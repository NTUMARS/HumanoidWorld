"""Prepare and run the fixed A1/A2/A3/A4/A7/A9/A11/A12/A26/A30/B1/C6 suites through the shared evaluation queue."""
from __future__ import annotations

import argparse
import json
import os
from importlib import import_module
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

from . import task_config
from .prepare_runs import inference_seed_for_case, prepare, select_case_range, select_cases, select_shard

REPO = Path(__file__).resolve().parents[2]
TASK_TEXT = {
    'C6': 'Open the bathroom door, take the tea bottle from the bathroom vanity and put it on the dining table.',  # configs/tasks/c6.yaml
    'B1': 'Pick up the rice ball with the left hand, put it into the microwave, and close the microwave door.',
    'A11': 'Grasp the carton in the second left cubby, pull it out, and place it upright on the table beneath the window.',
    'A2': 'Pick up the upright empty tumbler and place it upright in the tray on the same table.',
    'A26': 'Walk to the wall switch and turn on the room light.',
    'A12': 'Carry the parcel through the open door into the bedroom without touching the door or its frame.',
    'A3': 'Walk to the refrigerator, pull its upper door open with your right hand, '
          'release the handle and pull your hand back.',
    'A7': 'Use the right hand to close the open cabinet door, then withdraw.',
    'A1': 'Pick up the bread from the desk and put it into the open microwave.',  # configs/tasks/a1_bread_microwave.yaml
    'A9': 'Walk to the pedal bin and step on its pedal with the left foot to open the lid.',  # configs/tasks/a9.yaml
    'A4': 'Walk to the drying rack by the window and take the hanging garment down.',  # configs/tasks/a4.yaml
    'A30': None,  # filled below from configs/tasks/a30.yaml's instruction (the dataset's), the runner's default
}
# the queue also hands this text to the policy server, whose checkpoint must have been trained on the same instruction
TASK_TEXT['A30'] = ' '.join(yaml.safe_load((REPO / 'configs/tasks/a30.yaml').read_text())['instruction'].split())
# Policy seconds per rollout: A1 walks to the desk, grasps, carries and places (expert episodes 25.8 s on average after
# the stall trim, 29 s before it), so its budget is 60 s; A3 / A7 keep 30 s. A9: the standard pipeline's 60 s (its
# expert episodes take 6-9 s). A4: 60 s too (its expert episodes take about 12 s).
DEFAULT_BUDGET_S = {'A11':60,'A12':30,'A3':30,'A7':30,'A1':60,'A9':60,'A4':60,'B1':60,'A30':30,'A2':60,'A26':60,'C6':120}
# Tasks whose rollouts run the task's own evaluation script (evaluation/runners/<task>_gen_eval.py --case-id: a1/cases.py,
# a9/cases.py, a4/cases.py, b1/cases.py RUNNER) with the kosmo_assets download as --input for their E cases.
RUNNER_TASKS = ('A1', 'A9', 'A4', 'B1', 'C6')


def task_runner(task):
    return import_module(f'.{task.lower()}.cases', __package__).RUNNER


def run_list(path, rows):
    expected = '\n'.join(rows) + '\n'
    try:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(expected)
    except FileExistsError:
        if path.read_text(encoding='utf-8') != expected:
            raise ValueError(f'{path} contains a different set of rollouts')


def shard_pair(value):
    try:
        index, count = map(int, value.split('/'))
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected zero-based INDEX/COUNT, e.g. 0/4') from error
    return index, count


def parse_case_range(value):
    try:
        first, last = map(int, value.split(':'))
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected a one-based FIRST:LAST, e.g. 1:20') from error
    return first, last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tuple(TASK_TEXT))
    parser.add_argument('--suite', choices=('ordinary', 'generalization', 'all', 'smoke'), default='all')
    parser.add_argument('--category', choices=list('ABCDE'))
    parser.add_argument('--policy', action='append', required=True, help='Repeat for each registered policy/checkpoint')
    parser.add_argument('--shard', type=shard_pair, metavar='INDEX/COUNT',
                        help='Run a stable, zero-based subset of the cases for each policy')
    parser.add_argument('--case-range', type=parse_case_range, metavar='FIRST:LAST',
                        help='Run this slice of the fixed suite, inclusive and one-based')
    parser.add_argument('--task-text', help='Exact task label recorded by the served checkpoint')
    parser.add_argument('--budget-s', type=float, help='policy seconds (default: A3/A7 30, A1/A2/A4/A9/A26/B1 60, C6 120)')
    parser.add_argument('--task-protocol', help='A2: unique350_v2 (default) or published e10_v1; A26: switchonly_v3')
    parser.add_argument('--out', '--output', type=Path, required=True)
    parser.add_argument('--input', type=Path, help='A3 compiled cases, the A7 recorded source directory, or the '
                        'A1 / A9 / A4 / B1 kosmo_assets download (needed for their E cases), A11 inputs, or the A12 '
                        'asset directory')
    parser.add_argument('--task-config', type=Path,
                        help='A3/A7 task configuration (default configs/tasks/a3.yaml or a7.yaml); A3 cases must be '
                        'compiled from it')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='Write runs.txt locally without launching the queue')
    modes.add_argument('--dry-run', action='store_true', help='Print shared queue commands without starting workers')
    parser.add_argument('queue_args', nargs=argparse.REMAINDER, help='Shared queue options, following --')
    args = parser.parse_args()
    if args.task == 'C6' and (args.input is not None or args.category == 'E'):
        parser.error('C6 uses its fixed home scene and accepts only plain and A through D without --input')
    collection_task = args.task in ('A2', 'A26')
    if args.task_protocol and not collection_task:
        parser.error('--task-protocol is supported for A2/A26')
    if not collection_task and args.suite == 'smoke':
        parser.error('--suite smoke is supported for A2/A26; use --case-range for other tasks')
    if collection_task:
        from .collection_tasks import DEFAULT_PROTOCOL
        args.task_protocol = args.task_protocol or DEFAULT_PROTOCOL[args.task]
    if args.budget_s is None:
        args.budget_s = DEFAULT_BUDGET_S[args.task]
    if not collection_task:
        if int(args.budget_s) != args.budget_s:
            parser.error('Fixed runner budgets must be integer seconds')
        args.budget_s = int(args.budget_s)
    if args.budget_s <= 0:
        parser.error('--budget-s must be positive')
    queue_args = args.queue_args
    if queue_args and queue_args[0] != '--':
        parser.error('Pass shared queue options after --')
    queue_args = queue_args[1:]
    bound_options = {'--out', '--runs', '--task', '--task-for', '--runner', '--dry-run'}
    if any(arg.partition('=')[0] in bound_options for arg in queue_args):
        parser.error('The suite sets the rollout list, runner, and task instruction')
    if args.task == 'A11':
        if args.budget_s != 60:  # the protocol's budget; any policy may be evaluated (ACT/a11_grasp is the reference)
            parser.error('A11 uses a 60 s budget')
        if args.task_text not in (None, TASK_TEXT['A11']):
            parser.error('A11 uses its fixed instruction')
        args.input = args.input or REPO / 'cache/a11'
    if args.task == 'A12':
        if args.budget_s != 30:  # the protocol's budget; any policy may be evaluated (ACT/a12_step5000 is the reference)
            parser.error('A12 uses a 30 s budget')
        if args.task_text not in (None, TASK_TEXT['A12']):
            parser.error('A12 uses its fixed instruction')
        args.input = args.input or REPO / 'cache/a12'
        source = args.input.resolve()
        if source != (REPO / 'cache/a12').resolve():
            parser.error('Use the A12 assets installed by evaluation/run.py --task a12 --fetch')
    if args.input is None and args.task == 'A7':
        args.input = task_config.initial_state(task_config.load('A7', args.task_config))
    if not args.prepare_only and args.input is None and args.task == 'A3':
        parser.error('--input is required for A3; compile the A3 case archives first')
    try:
        rows = prepare(args.task, args.suite, args.policy, args.category, args.shard, args.case_range,
                       protocol=args.task_protocol)
        out = args.out.resolve()
        cases = select_case_range(select_shard(select_cases(args.task, args.suite, args.category,
                                                          protocol=args.task_protocol), args.shard), args.case_range)
        source = args.input.resolve() if args.task in ('A11', 'A12') else None
        if collection_task:
            if not (args.prepare_only or args.dry_run):
                from evaluation.collection_install import preflight
                preflight(args.task, args.policy)
        elif args.task == 'A30':
            if not (args.prepare_only or args.dry_run):
                from .sonic_runtime import require_standard_sonic
                require_standard_sonic()
        elif not (args.prepare_only or args.dry_run) and args.task in RUNNER_TASKS:
            from .preflight_assets import require_cases
            from .sonic_runtime import require_standard_sonic

            if args.input is None and any(case['category'] == 'E' for case in cases):
                raise ValueError(f'{args.task} E cases need --input: the kosmo_assets download '
                                 '(evaluation/task_suites/README.md)')
            source = args.input.resolve(strict=True) if args.input is not None else None
            require_standard_sonic()
            require_cases(args.task, cases, source=source)
            # the generated inputs (floor textures; A1 scaled bread visuals, A9 scaled bins, A4 scaled garments, B1 scaled rice balls, C6 scaled bottles), once and before any
            # worker starts
            subprocess.run([sys.executable, task_runner(args.task), '--prepare-inputs'], cwd=REPO, check=True,
                           env=dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in (
                               'src', 'whole_body_controller', 'whole_body_controller/external_dependencies/'
                               'unitree_sdk2_python', 'evaluation/runners', 'evaluation', '.'))))
        elif args.task not in ('A11', 'A12') and not (args.prepare_only or args.dry_run):
            from .preflight_assets import require_cases
            from .training_render import validate_assets

            source = args.input.resolve(strict=True)
            if args.task == 'A3':
                from .a3.case_inputs import case_paths
                config_digest = task_config.sha256('A3', args.task_config)
                for case in cases:
                    for file in case_paths(source, case['case_id']):
                        if not file.is_file():
                            raise FileNotFoundError(file)
                    receipt = json.loads(case_paths(source, case['case_id'])[1].read_text(encoding='utf-8'))
                    compiled = receipt.get('task_config_sha256')
                    if compiled is None:
                        print(f'warning: {case["case_id"]} was compiled without a task configuration', file=sys.stderr)
                    elif compiled != config_digest:
                        raise ValueError(f'{case["case_id"]} was compiled from another task configuration; '
                                         'recompile with evaluation.task_suites.prepare (or compile_case) and the same --task-config')
            else:
                for relative in ('execution.json', 'controls.jsonl', 'simulation/index.json'):
                    if not (source / relative).is_file():
                        raise FileNotFoundError(source / relative)
            from .sonic_runtime import require_standard_sonic
            require_standard_sonic()
            require_cases(args.task, cases)
            validate_assets(args.task, cases)
            # The OVRTX caches must render the kitchen materials as published for every concurrent renderer
            # (render_check.py): a cold cache can settle on fallback materials, one driver cache file per process.
            # A cache stamped for at least this many workers returns at once.
            workers = 2  # eval_queue's default
            for i, arg in enumerate(queue_args):
                if arg == '--workers' and i + 1 < len(queue_args):
                    workers = int(queue_args[i + 1])
                elif arg.startswith('--workers='):
                    workers = int(arg.partition('=')[2])
            subprocess.run([sys.executable, '-m', 'evaluation.task_suites.render_check', '--slots', str(workers)],
                           check=True)
        out.mkdir(parents=True, exist_ok=True)
        protocol = {
            'task': args.task,
            'policy_seed_protocol': f'{args.task.lower()}_layout_v1' if args.task in ('A11', 'A12') else 'suite_index_v1',
            'budget_s': args.budget_s,
            **({'task_config': {'path': str(task_config.config_path(args.task, args.task_config)),
                                'sha256': task_config.sha256(args.task, args.task_config)}}
               if args.task in ('A3', 'A7') else {}),
            'cases': [
                {'case_id': case['case_id'], 'scene_seed': case['scene_seed'],
                 'inference_seed': inference_seed_for_case(args.task, case['case_id'], args.task_protocol),
                 **({'layout_seed': case['layout_seed'], 'protocol': case['protocol']} if collection_task else {})}
                for case in cases
            ],
        }
        if args.task in ('B1', 'C6'):
            protocol.update(frame_fps=30, control_rate_hz=50)
        if args.task == 'A11':
            protocol.update(cases=cases, frame_fps=30, control_rate_hz=50)
        if collection_task:
            protocol.update(frame_fps=50, task_protocol=args.task_protocol, cases=cases,
                            policy_seed_protocol='collection_query_frame_v1',
                            inference_seed_definition=('policy_seed * 100000' if args.task == 'A2'
                                                       else 'rollout_seed + 1234'),
                            scope='standard' if args.suite == 'all' and not args.shard and not args.case_range
                            and args.budget_s == 60 else 'subset_or_diagnostic')
        run_list(out / 'seeds.json', json.dumps(protocol, indent=2).splitlines())
        if not (args.prepare_only or args.dry_run) and args.task != 'A30':
            from .runtime_receipt import build_receipt

            if collection_task:
                from .collection_receipt import build_receipt as collection_receipt
                receipt = collection_receipt(args, cases)
            else:
                receipt = build_receipt(args, source, cases)
            run_list(out / 'evaluation_protocol.json', json.dumps(receipt, indent=2).splitlines())
        run_list(out / 'runs.txt', rows)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.error(str(error))
    print(f'{args.task} {args.suite}: {len(rows)} rollouts in {out / "runs.txt"}', flush=True)
    if args.prepare_only:
        return 0
    if collection_task:
        from .collection_queue import run
        return run(args, cases, rows, queue_args)
    task = args.task.lower()
    if args.task in ('A11', 'A12'):
        package = 'a11' if args.task == 'A11' else 'parcel'
        root = shlex.quote(str(source).replace('{', '{{').replace('}', '}}'))
        runner = (f'-B -m evaluation.task_suites.{package}.runtime '
                  '--case-id {name} --seed {seed} '
                  '--policy {policy} --task-text {task} --output {output} --source ' + root)
        cards = os.environ.get('HB_ROLLOUT_GPUS', '').split(',')
        if len(set(cards)) > 1 and not any(arg.partition('=')[0] == '--stagger-s' for arg in queue_args):
            queue_args += ['--stagger-s', '4']
    elif args.task == 'A30':
        # the runner reads its instruction from configs/tasks/a30.yaml unless --task-text is given
        text_flag = f' --task-text {{task}}' if args.task_text is not None else ''
        runner = (f'-m evaluation.task_suites.a30.run_a30 --case-id {{name}} --seed {{seed}} --policy {{policy}} '
                  f'--budget-s {args.budget_s} --output {{output}}{text_flag}')
    elif args.task in RUNNER_TASKS:  # the task's own evaluation script (evaluation/runners; not imported from here)
        kosmo = ('' if args.input is None else
                 ' --kosmo-dir ' + shlex.quote(str(args.input.resolve()).replace('{', '{{').replace('}', '}}')))
        runner = (f'{task_runner(args.task)} --case-id {{name}} --seed {{seed}} --policy {{policy}} --task-text {{task}} '
                  f'--budget-s {args.budget_s} --output {{output}}{kosmo}')
    else:
        input_flag = '--input-dir' if args.task == 'A3' else '--source'
        source = shlex.quote(str(args.input.resolve()).replace('{', '{{').replace('}', '}}'))
        runner = (f'-m evaluation.task_suites.{task}.run_{task} --case-id {{name}} '
                  f'--seed {{seed}} --policy {{policy}} --budget-s {args.budget_s} --output {{output}} {input_flag} {source}')
        if args.task == 'A7':
            config = shlex.quote(str(task_config.config_path('A7', args.task_config).resolve()).replace('{', '{{').replace('}', '}}'))
            runner += f' --task-config {config}'
    if not any(option.partition('=')[0] == '--wait-empty-mb' for option in queue_args):
        # The queue's 28 GB startup threshold is unreachable on a 24 GB RTX 4090.
        queue_args = ['--wait-empty-mb', '0', *queue_args]
    command = [sys.executable, '-m', 'evaluation.eval_queue', '--out', str(out),
               '--task', (args.task_text if args.task_text is not None else TASK_TEXT[args.task]), '--runner', runner, *queue_args]
    if args.dry_run:
        command.append('--dry-run')
    if args.task not in ('A11', 'A12'):
        return subprocess.call(command, cwd=REPO)
    env = dict(os.environ, HB_OVRTX_CUDA_GPUS='0', OMP_NUM_THREADS='2')
    env[f'HB_{args.task}_ACT_CHECKPOINT'] = str(source / 'checkpoint')
    env.setdefault('HB_PYTHON', sys.executable)
    status = subprocess.call(command, cwd=REPO, env=env)
    if not args.dry_run and status == 0:
        if os.environ.get('HB_PREVIEW_FIRST_FRAME'):
            # PreviewStop ends the first query before the rollout has a verdict.
            # A reused scored directory can leave the queue with no new work.
            for row in rows:
                case_dir = out / row.split()[2]
                for view in ('ego_view', 'chest'):
                    image = case_dir / f'preview_{view}.png'
                    if not image.is_file():
                        parser.error(f'Missing preview image {image}. Use a fresh preview directory.')
            return 0
        if args.task == 'A11':
            from .a11.report import summarize
        else:
            from .parcel.report import summarize

        try:
            kwargs = {'source': source} if args.task == 'A11' else {}
            summary = summarize(out, cases, args.policy[0], **kwargs)
            run_list(out / 'summary.json', json.dumps(summary, indent=2).splitlines())
            print(json.dumps(summary))
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
