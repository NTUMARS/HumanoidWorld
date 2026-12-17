"""Settle the A11 or A12 live starts on a GPU, without a policy or cameras.

    .venv_sim/bin/python -m evaluation.task_suites.parcel.check_starts --task A12 --output results/a12-starts --workers 4

Run it from the repository root. Each case runs in its own process and leaves ``<case>/start_check.json``. Finished
cases are skipped on a rerun. A crashed case leaves no result and runs again next time. The exit status is 1 if any
start failed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from ..prepare_runs import select_cases
from .live_start import is_live, record

REPO = Path(__file__).resolve().parents[3]
PATHS = ('', 'src', 'whole_body_controller', 'whole_body_controller/external_dependencies/unitree_sdk2_python',
         'evaluation/runners', 'evaluation')


def run_case(task, name, output):
    """Run one case in its own process, with the paths and the controller reservation of a queued rollout."""
    from evaluation.controller_network import shared_environment
    from evaluation.task_dr.dr_fast import lease_domain

    env = dict(os.environ, HB_G1_LOOPBACK_RELAY='1', PXR_WORK_THREAD_LIMIT='1',
               PYTHONPATH=os.pathsep.join(str(REPO / path) for path in PATHS))
    env.setdefault('ISAACLAB_CHECKOUT', str(REPO / 'upstream/IsaacLab'))
    env.setdefault('CYCLONEDDS_HOME', str(REPO / 'whole_body_controller/runtime/cyclonedds'))
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    domain, lease = lease_domain(130)
    with lease, (folder / 'check.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'evaluation.task_suites.parcel.check_starts', '--task', task,
                        '--output', str(output), '--case-id', name], cwd=REPO, stdout=log, stderr=log,
                       env=shared_environment(env, domain))


def check(task, case, source, output):
    output.mkdir(parents=True, exist_ok=True)
    if task == 'A11':
        from ..a11.cases import adapt_limits, load_case
        from ..a11.runtime import build_env

        row, config, saved = load_case(source, case)
        adapt_limits(config)
        levels, layout_seed = ['L1', 'L3'], row['layout_seed']
    else:
        from .conditions import compile_case
        from .runtime import build_env, simulator_task

        config, levels, layout_seed, _, _ = compile_case(SimpleNamespace(**case), simulator_task(task)[1])
        saved = None
    result = dict(task=task, case_id=case['case_id'], layout_seed=layout_seed)
    try:
        with build_env(config, saved, output) as env:
            env.reset(layout_seed, levels)
            result.update(stable=True, start=record(env))
    except RuntimeError as error:
        if 'No stable start' not in str(error):
            raise  # a crash, e.g. out of GPU memory: leaves no result, so a rerun tries again
        result.update(stable=False, error=str(error))
    (output / 'start_check.json').write_text(json.dumps(result, indent=1) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, choices=('A11', 'A12'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1, help='cases to run at the same time')
    parser.add_argument('--case-id', help='one case, in this process')
    args = parser.parse_args()
    cases = [case for case in select_cases(args.task, 'all') if is_live(case)]
    if args.case_id:
        from evaluation.controller_network import validate_endpoint

        validate_endpoint()
        case = next(case for case in cases if case['case_id'] == args.case_id)
        check(args.task, case, REPO / 'cache' / args.task.lower(), args.output / args.case_id)
        return 0
    output = args.output.resolve()
    files = {case['case_id']: output / case['case_id'] / 'start_check.json' for case in cases}
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda name: run_case(args.task, name, output),
                      [name for name, file in files.items() if not file.is_file()]))
    failed = []
    for name, file in files.items():
        result = json.loads(file.read_text()) if file.is_file() else dict(stable=False, error='no result, see check.log')
        if not result['stable']:
            failed.append(name)
            print(name, result['error'], flush=True)
    print(f'{args.task}: {len(cases) - len(failed)}/{len(cases)} live starts are stable')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
