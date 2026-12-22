"""One case of the A30 fixed suite (cases.py): --case-id [POLICY/]ID runs evaluation/runners/a30_gen_eval.py with that case's
scene seed and inference seed. --seed, when given (evaluation/eval_queue.py passes the row's), must match the case.
Every other argument goes to a30_policy_eval.py (--policy, --budget-s, --output, --task-text, ...).

The start state is frame 0 of a training episode, from the start table starts.json next to this file (the 150
episodes of the trimmed training release): --start-dataset, else $A30_START_DATASET, else that table; a case refuses
to run without it (an unset start would quietly fall back to reset's own state and not be the suite's case).

    .venv_sim/bin/python -m evaluation.task_suites.a30.run_a30 --case-id B007 --policy ACT/<checkpoint> --output <dir>
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

from .cases import REPO, case_by_id

START_DATASET = Path(__file__).with_name('starts.json')  # frame 0 of the 150 training episodes


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i + 1]
        del argv[i:i + 2]
        return value
    return None


def main():
    argv = sys.argv[1:]
    name = _pop(argv, '--case-id')
    if name is None:
        raise SystemExit('run_a30: --case-id is required')
    case = case_by_id(name.rsplit('/', 1)[-1])
    seed = _pop(argv, '--seed')
    if seed is not None and int(seed) != case['scene_seed']:
        raise SystemExit(f"run_a30: --seed {seed} is not case {case['case_id']}'s scene seed {case['scene_seed']}")
    if '--inference-seed' in argv or '--gen-case' in argv:
        raise SystemExit('run_a30: the case fixes the inference seed and the generalization case')
    start = _pop(argv, '--start-dataset') or os.environ.get('A30_START_DATASET') or str(START_DATASET)
    if not (Path(start).is_file() or (Path(start) / 'meta/info.json').is_file()):
        raise SystemExit(f'run_a30: no start table or dataset at {start}')
    sys.path.insert(0, str(REPO / 'evaluation/runners'))
    sys.argv = [str(REPO / 'evaluation/runners/a30_gen_eval.py'), '--seed', str(case['scene_seed']),
                '--inference-seed', str(case['inference_seed']), '--start-dataset', start, *argv]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
