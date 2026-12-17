"""A30 fixed suite (as A3/A7): 50 ordinary + 300 generalization cases (A 100, B-E 50 each), the
same for every model. The cases are fixed in the versioned ``suite_20261212.json``: each has its case id, its scene
seed (the episode seed of a30_policy_eval.py: the L1 stand and L3 robot start, and the training start episode
seed % 150), its generalization case (evaluation/runners/a30_generalization.py ``PIPELINE``, the seed's offset) and its
inference seed (42-91 ordinary, 92-391 generalization: 42 + the case's index in the whole suite, as
evaluation/task_suites/prepare_runs.py). Shards and retries keep these assignments.

    .venv_sim/bin/python -m evaluation.task_suites.a30.cases --check   # the fixture matches the generator
    .venv_sim/bin/python -m evaluation.task_suites.a30.cases --write   # first build only (never overwrites)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).with_name('suite_20261212.json')
INFERENCE_SEED_BASE = 42
TRAINING_EPISODES = 150  # the c13 trimmed release (g1_sonic_inspire_a30_grip03): the start episode is seed % 150


def build():
    sys.path.insert(0, str(REPO/'evaluation/runners'))
    import a30_generalization as g
    cases = []
    for i in range(g.PLAIN_SIZE):
        seed = g.PLAIN_FIRST + i
        cases.append(dict(case_id=f'O{i+1:02d}', suite='ordinary', category='plain', scene_seed=seed,
                          start_episode=seed % TRAINING_EPISODES))
    counts = {}
    for i, (category, kind, params) in enumerate(g.PIPELINE):
        seed = g.SUITE_FIRST + i
        counts[category] = counts.get(category, 0) + 1
        case = g.suite_case(seed)
        entry = dict(case_id=f'{category}{counts[category]:03d}', suite='generalization', category=category,
                     kind=kind, params=dict(params), scene_seed=seed, start_episode=seed % TRAINING_EPISODES)
        if g.draw(case) is not None:
            entry['drawn'] = g.draw(case)
        if category == 'D':
            entry['start_episode'] = None  # D starts from its arm posture, not a training frame (use_dataset_start)
        cases.append(entry)
    for index, case in enumerate(cases):
        case['inference_seed'] = INFERENCE_SEED_BASE + index
    return dict(schema_version=1, task='a30_umbrella_stand', date='2026-12-12', ordinary=g.PLAIN_SIZE,
                generalization=len(g.PIPELINE), counts=dict(counts),
                seed_contract=dict(
                    scene='scene_seed = the a30 episode seed: reset(seed, L1 L3) draws the stand and robot start; the '
                          'robot and the umbrella start at frame 0 of training episode start_episode, carried onto '
                          'that start (D: its arm posture instead)',
                    model='inference_seed S: each policy request samples with S * 100000 + frame',
                    generalization='the case is fixed by the scene seed (a30_generalization.PIPELINE, offset from '
                                   f'{g.SUITE_FIRST}); E: the placed Kosmo scene in params'),
                budget_s=30, cases=cases)


def load():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def ordinary_cases():
    return [c for c in load()['cases'] if c['suite'] == 'ordinary']


def generalization_cases():
    return [c for c in load()['cases'] if c['suite'] == 'generalization']


def case_by_id(case_id):
    for case in load()['cases']:
        if case['case_id'] == case_id:
            return case
    raise KeyError(f'a30 case {case_id} is not in {FIXTURE.name}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = p.parse_args()
    text = json.dumps(build(), indent=1) + '\n'
    if args.write:
        with FIXTURE.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
        print('wrote', FIXTURE)
    elif FIXTURE.read_text(encoding='utf-8') != text:
        raise SystemExit(f'{FIXTURE} differs from the generator')
    else:
        print(FIXTURE.name, 'matches')


if __name__ == '__main__':
    main()
