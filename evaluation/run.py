"""One entry point for the benchmark's closed-loop policy evaluations.

Every task is one YAML file, evaluation/tasks/<robot>/<task>.yaml: robot, task config, scene, asset groups, runner,
budget, rollouts per category and optional reference metadata. G1 runs require an explicit policy. This
script uses the pinned HumanoidWorld_assets release, the original sources with --from-sources,
or the installed local G1 bundle with --offline. Only explicit policy selections request model assets.

    python evaluation/run.py --list                              # G1 tasks and blocked categories
    python evaluation/run.py --task b17 --fetch             # download + verify its assets
    python evaluation/run.py --task b17 --check             # verify only (no network, no writes)
    python evaluation/run.py --task a20 --policy ACT/a20_b512_s4000 --category plain --n 1
    python evaluation/run.py --robot g1 --all --policy-map policies.json --category plain --dry-run
    python evaluation/run.py --robot h2 --all                    # every category of every H2 task
    python evaluation/run.py --summary [--results results]       # success table of every finished rollout

Policies are `<Family>/<checkpoint>` entries of evaluation/policy/<Family>/deploy.yml (checkpoint path + python).
Results go to --out (default results/eval/<task>/<policy>/<category>/). The simulation interpreter is HB_PYTHON
(default .venv_sim/bin/python). GPUs: --gpus (rollouts) and --server-gpu (policy server).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Match the runner's import order even when an interpreter has another editable checkout.
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'evaluation')]
TASKS = ROOT / 'evaluation/tasks'
CATEGORIES = ('plain', 'A', 'B', 'C', 'D', 'E')
GEN_ORDER = ('A', 'B', 'C', 'D', 'E')  # generalization seed blocks follow this order (seed_base + offset)
G1_POLICY = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*')
# Include the checkout for evaluation.hb_eval.hub in prepare scripts and runners.
G1_PATH = ['', 'src', 'whole_body_controller', 'whole_body_controller/external_dependencies/unitree_sdk2_python',
           'evaluation/runners', 'evaluation']


def task_text(spec, args):
    """Instruction for the policy server: --task-text, else the YAML's task_text, else task_config's instruction."""
    if args.task_text or spec.get('task_text'):
        return args.task_text or spec['task_text']
    config = spec.get('task_config')
    text = yaml.safe_load((ROOT / config).read_text()).get('instruction', '') if config else ''
    if not text:
        print(f'{spec["id"]}: no task text in the YAML or task_config; the policy server gets an empty one', file=sys.stderr)
    return ' '.join(str(text).split())


def policy_checkpoint(spec: dict, policy: str) -> str:
    """`<Policy>/<checkpoint>` of a task policy: a10_dr keys map through the YAML's `policies`; a bare `<Policy>` means
    its deploy.yml default checkpoint."""
    policy = (spec.get('policies') or {}).get(policy, policy)
    family, _, name = policy.partition('/')
    deploy = ROOT / 'evaluation/policy' / family / 'deploy.yml'
    if deploy.is_file():
        deployed = yaml.safe_load(deploy.read_text())
        name = name or deployed['default_checkpoint']
        entry = (deployed.get('checkpoints') or {}).get(name)
        path = entry.get('path') if isinstance(entry, dict) else entry
        # an alias of another published checkpoint (ACT/interface_check -> checkpoints/ACT/b1v2_b512_s4000)
        if isinstance(path, str) and path.startswith(f'checkpoints/{family}/'):
            name = path.split('/')[2]
    return f'{family}/{name}' if name else policy


def load_tasks() -> dict[str, dict]:
    tasks = {}
    for path in sorted(TASKS.glob('*/*.yaml')):
        if path.parent.name == 'g1' and path.stem == 'a26':
            continue  # The archived hybrid controller is outside the public G1 suite.
        spec = yaml.safe_load(path.read_text())
        if spec['id'] != path.stem or spec['robot'] != path.parent.name:
            raise ValueError(f'{path}: id/robot must match the file name and folder')
        if spec['robot'] == 'g1' and 'default_policy' in spec:
            spec.setdefault('reference_policy', spec.pop('default_policy'))
        spec['_path'] = path
        tasks[spec['id']] = spec
    return tasks


def explicit_policies(selected, tasks, args):
    """Resolve the complete selection before starting any of the jobs."""
    supplied = {}
    if args.policy_map is not None:
        supplied = json.loads(args.policy_map.read_text(encoding='utf-8'))
        if not isinstance(supplied, dict) or not supplied:
            raise ValueError('--policy-map expects a JSON object mapping task ids to Family/checkpoint')
        unknown = set(supplied) - tasks.keys()
        if unknown:
            raise ValueError('unknown tasks in --policy-map: ' + ', '.join(sorted(unknown)))
    result = {}
    for spec in selected:
        task = spec['id']
        policy = supplied.get(task) if supplied else args.policy
        if supplied and task not in supplied:
            raise ValueError(f'--policy-map is missing {task}')
        if spec['robot'] == 'g1':
            if policy is None and not supplied and (args.fetch or args.check or args.prepare):
                result[task] = None
                continue
            if not isinstance(policy, str) or not (
                    G1_POLICY.fullmatch(policy) or policy in (spec.get('policies') or {})):
                raise ValueError(f'{task}: specify --policy Family/checkpoint or --policy-map FILE '
                                 '(G1 has no implicit model)')
            if policy in ('ACT/g1_diagnostic_a12', 'ACT/g1_diagnostic_a20'):
                raise ValueError(f'{task}: {policy} has been retired. Use ACT/interface_check with --n or --pick '
                                 'for a diagnostic run, or specify a task policy')
        elif policy is None:
            policy = spec.get('default_policy')
        result[task] = policy
    return result


def check_network():
    """Test the selected simulation transport before starting a GPU server."""
    if os.environ.get('HB_ROLLOUT_WRAPPER') == 'env':
        from evaluation.controller_network import check_shared
        try:
            domain = check_shared()
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'G1 loopback endpoint unavailable: {exc}', file=sys.stderr)
            return False
        print(f'G1 shared loopback ready. Verified a controller lease on DDS domain {domain}.')
        return True
    from evaluation.eval_queue import rollout_wrapper
    test = """
import os, socket, sys
interfaces = {name for _, name in socket.if_nameindex()}
if interfaces != {'lo'} or os.stat('/proc/self/ns/net').st_ino == int(sys.argv[1]):
    sys.exit(f'expected an independent loopback network, found {sorted(interfaces)}')
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as channel:
    channel.bind(('127.0.0.1', 0))
print('HB_PRIVATE_LOOPBACK_OK')
"""
    try:
        cmd = [*rollout_wrapper(), os.environ.get('HB_PYTHON') or sys.executable,
               '-I', '-B', '-S', '-c', test, str(os.stat('/proc/self/ns/net').st_ino)]
        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=20)
        if proc.returncode == 0 and 'HB_PRIVATE_LOOPBACK_OK' in proc.stdout.splitlines():
            print('Private loopback network ready.')
            return True
        reason = (proc.stderr or proc.stdout).strip()[:360]
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        reason = str(exc)
    print(f'The configured private rollout wrapper failed its loopback check: {reason}', file=sys.stderr)
    return False


def check_b5_reference(policy):
    """Verify the protocol files only when the actual B5 reference was requested."""
    inputs = json.loads((ROOT / 'configs/examples/b5_policy_evaluation/inputs.json').read_text())
    checkpoint = inputs['checkpoint']
    if policy != checkpoint['policy']:
        return
    from policy_client import resolve_policy
    directory = Path(resolve_policy(policy)['checkpoint_path'])
    differences = []
    for name, expected in checkpoint['sha256'].items():
        h = hashlib.sha256()
        with (directory / name).open('rb') as f:
            for data in iter(lambda: f.read(4 << 20), b''):
                h.update(data)
        if h.hexdigest() != expected:
            differences.append(name)
    if differences:
        raise ValueError(f"{policy}: {', '.join(differences)} differ from B5 inputs.json. "
                         "Obtain the original reference files or specify your own policy.")


def blocked(spec: dict, category: str) -> str | None:
    b = spec.get('blocked') or {}
    return b.get('all') or b.get(category)


def blocked_cases(spec: dict, args) -> set[str]:
    """Case names a task's YAML `blocked_cases:` holds out ({category: {cases: [...], reason: ...}}), e.g. the E cases of a
    room outside the 25 kosmo_assets environments. Always held out: --include-blocked lifts only category blocks."""
    return {c for entry in (spec.get('blocked_cases') or {}).values() for c in entry.get('cases', [])}


def env_for(spec: dict, args) -> dict:
    env = dict(os.environ)
    if spec.get('robot') == 'g1' and env.get('HB_ROLLOUT_WRAPPER', 'env') == 'env':
        env['HB_G1_LOOPBACK_RELAY'] = '1'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / p) for p in G1_PATH] + [env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    env.setdefault('HB_PYTHON', str(ROOT / '.venv_sim/bin/python'))
    env['HB_REPO'] = str(ROOT)
    env['HB_DR_GPUS'] = args.gpus
    env['HB_ROLLOUT_GPUS'] = args.gpus
    env['HB_SERVER_GPUS'] = str(args.server_gpu)
    env.setdefault('PXR_WORK_THREAD_LIMIT', '1')
    return env


_PIPELINE_SNIPPET = """
import importlib, json, sys
m = importlib.import_module(sys.argv[1]); first = int(sys.argv[2])
def category(i):
    if hasattr(m, 'suite_case'):
        case = m.suite_case(first + i)
        return case['category'] if isinstance(case, dict) else case[0]
    entry = m.PIPELINE[i]
    return entry['category'] if isinstance(entry, dict) else entry[0]
print(json.dumps([category(i) for i in range(len(m.PIPELINE))]))
"""


def pipeline_categories(spec: dict) -> list[str]:
    """Category of each generalization seed (offset from seeds.generalization), read from the task's pipeline module
    (YAML `pipeline:`, e.g. b6_generalization): the suites interleave A..E in blocks, so a category is not one run of
    seeds."""
    py = os.environ.get('HB_PYTHON', str(ROOT / '.venv_sim/bin/python'))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in G1_PATH))
    out = subprocess.run([py, '-c', _PIPELINE_SNIPPET, spec['pipeline'], str(spec['seeds']['generalization'])],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def seeds_for(spec: dict, category: str, n: int) -> list[int]:
    s = spec['seeds']
    if category == 'plain':
        return list(range(s['plain'], s['plain'] + n))
    if spec.get('pipeline'):  # interleaved suites: the first n seeds whose pipeline case is of this category
        cats = pipeline_categories(spec)
        return [s['generalization'] + i for i, c in enumerate(cats) if c == category][:n]
    offset = 0
    for c in GEN_ORDER:
        if c == category:
            break
        offset += spec['categories'].get(c, 0)
    return list(range(s['generalization'] + offset, s['generalization'] + offset + n))


def picked(rows: list, args) -> list:
    """rows at the --pick positions (1-based), in that order."""
    return [rows[int(k) - 1] for k in args.pick.split(',')]


def pick_jobs(jobs_file: Path, out: Path, args) -> Path:
    """A jobs file of the --pick rows of jobs_file, its relative paths made absolute, written under out."""
    base = jobs_file.resolve().parent
    rows = [[base / v if j in (2, 4) and v else v for j, v in enumerate(row)]
            for row in picked(json.loads(jobs_file.read_text()), args)]
    path = out / 'picked_jobs.json'
    if args.dry_run:
        return path.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([[str(v) if isinstance(v, Path) else v for v in row] for row in rows], indent=0))
    return path.resolve()


def validate_g1_budget(spec, seconds):
    """Check the entire selection before any task installs inputs or starts a worker."""
    if seconds is None or spec['robot'] != 'g1':
        return
    task, kind = spec['id'], spec['runner']['kind']
    if task in ('a10', 'a20', 'b5'):
        # A10 uses its config. B5 and A20 generalization use cohort plans.
        # A shortened A20 plain rollout does not emit a verdict for the queue.
        raise ValueError(f'{task}: fixed protocol, omit --budget-s')
    if task in ('a11', 'a12') and seconds != spec['budget_s']:
        raise ValueError(f"{task}: fixed {spec['budget_s']} s protocol, omit --budget-s")
    if kind == 'task_suites' and task != 'a2' and not float(seconds).is_integer():
        raise ValueError(f'{task}: --budget-s requires whole seconds')
    if (kind == 'queue' and seconds < 1/30) or (task == 'a2' and seconds < 1/50):
        raise ValueError(f'{task}: --budget-s must allow at least one policy frame')


def commands(spec: dict, category: str, policy: str, out: Path, args) -> list[list[str]]:
    """The runner command(s) of one task category, as argv lists run from the repository root."""
    py = os.environ.get('HB_PYTHON', str(ROOT / '.venv_sim/bin/python'))
    runner, n = spec['runner'], args.n or spec['categories'][category]
    if args.pick:
        n = len(args.pick.split(','))
    kind = runner['kind']
    if kind == 'task_dr':  # B17 / A5 / A29: jobs files evaluation/<suite>/jobs/<category>_350.json
        cmd = [py, 'evaluation/task_dr/dr_fast.py', '--suite', runner['suite'], '--category', category,
               '--models', policy, '--workers', str(args.workers), '--server-gpu', str(args.server_gpu),
               '--limit', str(n)]
        if args.pick:
            cmd += ['--jobs-file', str(pick_jobs(ROOT / 'evaluation' / runner['suite'] / 'jobs' / f'{category}_350.json',
                                                 out, args))]
        return [cmd + (['--budget-s', str(args.budget_s)] if args.budget_s else [])]
    if kind == 'a10_dr':
        cmd = [py, 'evaluation/a10_dr/dr_fast.py', '--category', runner['plain']['category'] if category == 'plain'
               else category, '--models', policy, '--workers', str(args.workers), '--server-gpu', str(args.server_gpu)]
        if category == 'plain':
            if args.pick:
                raise SystemExit('a10 plain: --pick is not supported (seeded), use --n')
            cmd += ['--seeds', str(n), '--seed-base', str(runner['plain']['seed_base'])]
        else:
            jobs = ROOT / 'evaluation/a10_dr/jobs' / runner['jobs'][category]
            cmd += ['--jobs-file', str(pick_jobs(jobs, out, args)) if args.pick else str(jobs.relative_to(ROOT)),
                    '--limit', str(n)]
        return [cmd]
    if kind == 'task_suites':  # A3 / A7 / A12
        suite = 'ordinary' if category == 'plain' else 'generalization'
        cmd = [py, '-m', 'evaluation.task_suites.run_suite', '--task', runner['task'], '--suite', suite,
               '--policy', policy, '--out', str(out), '--budget-s', str(args.budget_s or spec['budget_s']),
               '--case-range', f'1:{n}']
        if category != 'plain':
            cmd += ['--category', category]
        if runner.get('input'):
            cmd += ['--input', runner['input']]
        if args.pick:  # one run per picked case, each in its own folder
            cmds = []
            for k in args.pick.split(','):
                one = [v for v in cmd]
                one[one.index('--case-range') + 1] = f'{int(k)}:{int(k)}'
                one[one.index('--out') + 1] = str(out / f'case{int(k):03d}')
                cmds.append(one + ['--', '--workers', str(args.workers)])
            return cmds
        return [cmd + ['--', '--workers', str(args.workers)]]
    if kind in ('queue', 'queue_cases'):  # per-seed runners through evaluation/eval_queue.py
        if kind == 'queue_cases':
            cohort = 'plain' if category == 'plain' else 'generalization'
            rows = [r for r in subprocess.run(
                [py, *shlex.split(runner['list'].format(cohort=cohort))], cwd=ROOT, env=env_for(spec, args),
                capture_output=True, text=True, check=True).stdout.splitlines()
                if r.strip() and (category == 'plain' or r.split()[-1].startswith(category))
                and r.split()[-1] not in blocked_cases(spec, args)]
            rows = picked(rows, args) if args.pick else rows[:n]
            runs = [f'{policy} {r.split()[-2]} {r.split()[-1]}' for r in rows]
            template = runner['rollout']
        else:
            template = runner['plain' if category == 'plain' else 'generalization']
            if spec['robot'] == 'g1' and args.budget_s is not None:
                # B8 already specifies its standard budget. Preserve the unquoted
                # placeholders so eval_queue can safely quote each substituted value.
                option = f'--budget-s {args.budget_s}'
                template, replaced = re.subn(r'(?<!\S)--budget-s(?:\s+|=)\S+', option, template)
                if not replaced:
                    template += ' ' + option
            if '{name}' in template:  # case-named generalization (A001..E050)
                held = blocked_cases(spec, args)
                every = seeds_for(spec, category, spec['categories'][category])
                runs = [f'{policy} {seed} {category}{i + 1:03d}' for i, seed in enumerate(every)
                        if f'{category}{i + 1:03d}' not in held]
                runs = picked(runs, args) if args.pick else runs[:n]
            else:
                every = seeds_for(spec, category, spec['categories'].get(category, n) if args.pick else n)
                runs = [f'{policy} {seed} {category}_{seed}' for seed in (picked(every, args) if args.pick else every)]
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'runs.txt').write_text('\n'.join(runs) + '\n')
        cmd = [py, 'evaluation/eval_queue.py', '--out', str(out), '--runner', template, '--task',
               task_text(spec, args), '--workers', str(args.workers),
               '--wait-empty-mb', str(args.wait_empty_mb), '--device', 'cuda:0']
        return [cmd + ['--runs-json', json.dumps(runs)] + (['--dry-run'] if args.dry_run else [])]
    raise ValueError(f'{spec["_path"]}: unknown runner kind {kind!r}')


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', action='append', default=[], help='task id (repeatable)')
    p.add_argument('--robot', choices=('g1', 'h2'), default='g1', help='robot suite (default: g1)')
    p.add_argument('--all', action='store_true', help='every task (of --robot)')
    p.add_argument('--category', action='append', choices=CATEGORIES, help='default: every category, plain first')
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--policy', help='explicit Family/checkpoint for all selected tasks (A10 also accepts ode)')
    choice.add_argument('--policy-map', type=Path, help='JSON object mapping each selected task id to a policy')
    p.add_argument('--check-network', action='store_true', help='test controller loopback endpoints, then exit')
    p.add_argument('--n', type=int, help='rollouts per category (smoke); default: the standard count')
    p.add_argument('--pick', help='only these cases of the category, 1-based positions in its standard list '
                   '(comma-separated, e.g. 1,11,21: one case per E room); overrides --n')
    p.add_argument('--out', type=Path, help='default results/eval/<task>/<policy>/<category>')
    p.add_argument('--gpus', default='0', help='rollout GPUs, comma-separated')
    p.add_argument('--server-gpu', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--wait-empty-mb', type=int, default=0)
    p.add_argument('--budget-s', type=float, help='diagnostic policy seconds on runners that support overrides')
    p.add_argument('--task-text', help='instruction for the policy server (per-seed runners)')
    p.add_argument('--list', action='store_true')
    p.add_argument('--summary', action='store_true', help='print the success table of the results and stop')
    p.add_argument('--results', type=Path, default=ROOT / 'results', help='root for rollouts and automatic success reports, also read by --summary')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--fetch', action='store_true', help='download + verify assets, then stop')
    mode.add_argument('--check', action='store_true', help='verify assets only (no network, no writes)')
    mode.add_argument('--prepare', action='store_true',
                      help='install assets and prepare all categories without launching rollouts')
    p.add_argument('--from-sources', action='store_true',
                   help='use original asset sources, or check a legacy offline bundle with --offline')
    p.add_argument('--offline', action='store_true',
                   help='use the local G1 bundle for all task inputs, without contacting Hub repositories')
    p.add_argument('--skip-assets', action='store_true')
    p.add_argument('--reuse-from', action='append', type=Path, default=[],
                   help='another checkout whose verified asset files are copied instead of downloaded')
    p.add_argument('--include-blocked', action='store_true', help='run categories marked blocked anyway')
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    args = p.parse_args()
    if args.robot == 'g1' or args.check_network:
        os.environ.setdefault('HB_ROLLOUT_WRAPPER', 'env')
    if args.check_network:
        return 0 if check_network() else 1

    tasks = load_tasks()
    if args.summary:
        from evaluation.hb_eval.summary import table
        print(table(args.results.resolve(), tasks))
        return 0
    if args.list:
        for t in tasks.values():
            if args.robot and t['robot'] != args.robot:
                continue
            cats = ' '.join(f'{c}:{n}' + ('(blocked)' if blocked(t, c) else '') for c, n in t['categories'].items())
            label = ''
            if t['robot'] == 'g1':
                ref = t.get('reference_policy') or 'none'
                label = f'  --policy required (reference: {ref})'
            print(f'{t["robot"]:3} {t["id"]:16} {t["runner"]["kind"]:12} {cats}{label}')
            for k, v in (t.get('blocked') or {}).items():
                print(f'      blocked {k}: {v}')
        return 0
    if 'a26' in args.task:
        p.error('a26 requires a separate hybrid controller and is not in the public G1 suite')
    if args.n is not None and args.n < 1:
        p.error('--n must be positive')
    if args.budget_s is not None and not (0 < args.budget_s < float('inf')):
        p.error('--budget-s must be positive and finite')
    if args.category and len(args.category) != len(set(args.category)):
        p.error('duplicate --category')
    if len(args.task) != len(set(args.task)):
        p.error('duplicate --task')
    if args.workers < 1:
        p.error('--workers must be positive')
    if args.pick:
        try:
            positions = [int(k) for k in args.pick.split(',')]
        except ValueError:
            p.error('--pick expects comma-separated positive positions')
        if min(positions) < 1 or len(set(positions)) != len(positions):
            p.error('--pick positions must be unique and 1-based')
    unknown = set(args.task) - tasks.keys()
    if unknown:
        p.error('unknown tasks: ' + ', '.join(sorted(unknown)))
    selected = [tasks[t] for t in args.task] if args.task else (
        [t for t in tasks.values() if not args.robot or t['robot'] == args.robot] if args.all else [])
    if not selected:
        p.error('give --task, or --all [--robot g1|h2], or --list')
    if args.pick or args.n is not None:
        for task in selected:
            for category in args.category or task['categories']:
                if category not in task['categories'] or blocked(task, category) and not args.include_blocked:
                    continue
                count = task['categories'][category] - len([case for case in blocked_cases(task, args)
                                                           if case.startswith(category)])
                requested = max(positions) if args.pick else args.n
                if requested > count:
                    p.error(f"{task['id']} {category}: requested position or count {requested} exceeds {count}")
    if args.category and not any(cat in spec['categories'] for spec in selected for cat in args.category):
        p.error('none of the selected tasks provides the requested categories')
    if args.robot and any(t['robot'] != args.robot for t in selected):
        p.error('Selected tasks must match --robot (default g1). Use --robot h2 for H2 tasks.')
    try:
        for spec in selected:
            validate_g1_budget(spec, args.budget_s)
        policies = explicit_policies(selected, tasks, args)
    except (OSError, ValueError) as error:
        p.error(str(error))

    asset_only = args.fetch or args.check or args.prepare
    for probe in ('ACT/interface_check', 'ACT/asset_probe'):
        if probe in policies.values() and not (asset_only or args.dry_run or args.n or args.pick):
            p.error(f'{probe} requires --n or --pick. Use a task policy for a full evaluation')
    if args.offline:
        os.environ['HB_OFFLINE'] = '1'
    offline = os.environ.get('HB_OFFLINE') == '1'
    if offline:
        if any(t['robot'] != 'g1' for t in selected):
            p.error('the offline evaluation bundle only supports --robot g1')
        from evaluation.offline_prepare import configure_offline, prepare as prepare_offline
        configure_offline()
    from evaluation.hb_eval import assets
    lock = assets.load_lock()
    known, unpublished = set(lock['groups']), set(lock.get('missing') or {})
    # Offline runs verify the same pinned release as online runs, including the runtime archives.
    release = None if args.from_sources or args.skip_assets else assets.release_lock()
    verified_paths = set()
    preview = bool(os.environ.get('HB_PREVIEW_FIRST_FRAME'))
    args.results = args.results.resolve()
    if not args.out and preview:
        args.results = args.results / 'preview'
    if not args.out and (args.budget_s is not None or args.task_text is not None):
        tag = hashlib.sha256(json.dumps([args.budget_s, args.task_text]).encode()).hexdigest()[:12]
        args.results = args.results / 'diagnostics' / tag
    report = None
    if not (asset_only or args.dry_run or preview):
        from evaluation.hb_eval.reporting import Report
        report = Report(selected, policies, args)
    status = 0
    network_ok = None
    checked_groups = set()
    for spec in selected:
        policy = policies[spec['id']]
        if (spec['robot'] != 'g1' and policy and not (args.policy or args.policy_map)
                and f"ckpt:{policy_checkpoint(spec, policy)}" in unpublished):
            policy = None
        if not policy and spec['robot'] != 'g1' and not asset_only:
            print(f'{spec["id"]}: no reference policy is published for this task; pass --policy <Policy>/<checkpoint>')
            status = 1
            continue
        if spec['robot'] == 'g1' and not (asset_only or args.dry_run):
            os.environ.setdefault('HB_ROLLOUT_WRAPPER', 'env')
            if network_ok is None:
                network_ok = check_network()
            if not network_ok:
                print(f'{spec["id"]}: blocked by network isolation', file=sys.stderr)
                status = 1
                continue
        checkpoint = f"ckpt:{policy_checkpoint(spec, policy)}" if policy else None
        groups = spec['assets'] + ([checkpoint] if checkpoint in known else [])
        if not args.skip_assets and not args.dry_run:
            try:
                if release is not None and spec['id'] in release['tasks']:
                    verified = assets.install_release(spec['id'], check_only=args.check or offline,
                                                      offline=offline, verified_paths=verified_paths)
                    print(spec['id'], 'assets', verified, flush=True)
                    # The release handles task files. Checkpoints remain independently pinned.
                    groups = [checkpoint] if checkpoint in known else []
                pending = [name for name in groups if name not in checked_groups]
                if pending:
                    verified = assets.install(pending, check_only=args.check or offline, offline=offline,
                                              reuse_from=tuple(args.reuse_from))
                    print(spec['id'], 'assets', verified, flush=True)
                    checked_groups.update(pending)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                print(f'{spec["id"]}: assets not ready: {exc}', file=sys.stderr)
                status = 1
                continue
        if offline and not args.dry_run and spec.get('prepare'):
            try:
                prepare_offline(spec['id'], check_only=args.check)
                print(spec['id'], 'prebuilt inputs verified', flush=True)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                print(f"{spec['id']}: offline inputs not ready: {exc}", file=sys.stderr)
                status = 1
                continue
        if spec['robot'] == 'g1' and not args.dry_run:
            if spec['id'] == 'b5' and policy and not args.fetch:
                try:
                    check_b5_reference(policy)
                except (OSError, ValueError, KeyError) as error:
                    print(f'b5: {error}', file=sys.stderr)
                    status = 1
                    continue
            if policy is None:
                print(f'{spec["id"]}: task assets only, no policy selected')
            elif checkpoint not in known and not (
                    spec['id'] in {'a2', 'a11'} and policy == spec.get('reference_policy')):
                from policy_client import missing_files, resolve_policy
                try:
                    config = resolve_policy(policy)
                    absent = missing_files(config)
                    if absent:
                        raise FileNotFoundError(', '.join(absent))
                    if spec['id'] in {'a11', 'a12'}:
                        from evaluation.task_suites.checkpoint_files import weight_files
                        if not weight_files(config['checkpoint_path']):
                            raise ValueError('this suite requires model.pt or safetensors for its SHA-256 receipt')
                    if config['action_space'] != 'sonic_dfx6':
                        raise ValueError(f"expected sonic_dfx6, found {config['action_space']}")
                    if spec['id'] == 'a2':
                        cfg = json.loads((Path(config['checkpoint_path']) / 'config.json').read_text())
                        if (cfg.get('dataset', {}).get('fps') != 50
                                or cfg.get('contract', {}).get('name') != 'g1_sonic_cmd'):
                            raise ValueError('A2 needs dataset.fps=50 and contract.name=g1_sonic_cmd')
                except (KeyError, ValueError, OSError) as error:
                    print(f'{spec["id"]}: supply a locally installed policy {policy}: {error}', file=sys.stderr)
                    status = 1
                    continue
            elif checkpoint not in known and not offline:
                print(f'{spec["id"]}: reference model installed during task preparation, not checked here')
        if args.fetch or args.check:
            continue
        prepared = offline
        categories = args.category
        if args.prepare or not categories:
            categories = [c for c in CATEGORIES if c in spec['categories']]
        for category in categories:
            if category not in spec['categories']:
                print(f'{spec["id"]}: no category {category}')
                continue
            if not prepared and spec.get('prepare') and not (blocked(spec, category) and not args.include_blocked):
                # one-time inputs of the task (YAML `prepare:`, argv after the simulator python, from the repo
                # root); each step skips what is already there and verified
                prepared = True
                prepare_failed = False
                for step in spec['prepare']:
                    if isinstance(step, dict):  # {run: argv, categories: [...]}: only when one of those categories runs
                        if not set(step.get('categories', CATEGORIES)) & set(categories):
                            continue
                        step = step['run']
                    cmd = [os.environ.get('HB_PYTHON', str(ROOT / '.venv_sim/bin/python')), *shlex.split(step)]
                    print('+', shlex.join(cmd), flush=True)
                    if args.dry_run:
                        continue
                    try:
                        rc = subprocess.run(cmd, cwd=ROOT, env=env_for(spec, args)).returncode
                    except OSError as exc:
                        print(f'{spec["id"]}: cannot start preparation: {exc}', file=sys.stderr)
                        rc = 1
                    if rc:
                        print(f'{spec["id"]}: prepare step failed: {step}')
                        status = 1
                        prepare_failed = True
                        break
                if prepare_failed:
                    break
            if args.prepare:
                if prepared or not spec.get('prepare'):
                    break
                continue
            if blocked(spec, category) and not args.include_blocked:
                print(f'{spec["id"]} {category}: skipped, blocked: {blocked(spec, category)}')
                continue
            out = args.out or args.results / 'eval' / spec['id'] / policy.replace('/', '__') / category
            if args.out and len(selected) > 1:
                out = out / spec['id'] / policy.replace('/', '__')
            if args.out and len(categories) > 1:
                out = out / category
            out = out.resolve()
            env = env_for(spec, args)
            if args.out and spec['runner']['kind'] in ('task_dr', 'a10_dr') and 'HB_DR_OUT' not in env:
                env['HB_DR_OUT'] = str(args.out.resolve() / 'work' / spec['id'])
            env.setdefault('HB_DR_OUT', str(args.results / 'work' / spec['id']))
            try:
                planned = commands(spec, category, policy, out, args)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"{spec['id']} {category}: cannot plan: {exc}", file=sys.stderr)
                status = 1
                continue
            for cmd in planned:
                print('+', shlex.join(cmd), flush=True)
                if args.dry_run and spec['runner']['kind'] not in ('queue', 'queue_cases'):
                    continue
                try:
                    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
                except OSError as exc:
                    print(f"{spec['id']} {category}: {exc}", file=sys.stderr)
                    rc = 1
                if report is not None:
                    report.count(spec, category, policy, cmd, env, rc)
                if rc:
                    status = 1
            if (spec['id'] == 'a2' and category == 'plain' and not args.dry_run and not preview
                    and not args.pick and (args.n is None or args.n == 50)):
                receipt = out / 'SUMMARY.json'
                try:
                    verdict = json.loads(receipt.read_text()).get(policy, {}).get('status')
                except (OSError, ValueError, AttributeError):
                    verdict = None
                if verdict != 'complete':
                    print(f"A2: paused after ordinary runs ({verdict or 'missing receipt'})")
                    status = 1
                    break
    return report.finish(status) if report is not None else status


if __name__ == '__main__':
    sys.exit(main())
