"""Create deterministic A3/A7/A1/A9/A4/B1/C6/A11/A12/A30 fixed-seed run lists for evaluation/eval_queue.py."""
from __future__ import annotations
import argparse
from functools import cache
import re
from pathlib import Path

def select_cases(task, suite, category=None, protocol=None):
    if task in ('A2', 'A26'):
        from .collection_tasks import selected_cases
        return selected_cases(task, suite, category, protocol)
    if task == 'A3':
        from .a3.a3_cases import ordinary_cases, load_cases

        def generalization():
            return load_cases()['cases']
    elif task == 'A7':
        from .a7.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A1':
        from .a1.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'B1':
        from .b1.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A9':
        from .a9.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A4':
        from .a4.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'C6':
        from .c6.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A11':
        from .a11.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A12':
        from .parcel.cases import ordinary_cases, generalization_cases as generalization
    elif task == 'A30':
        from .a30.cases import ordinary_cases, generalization_cases as generalization
    else:
        raise ValueError('task must be A3, A7, A1, A9, A4, B1, C6, A11, A12 or A30')
    if suite not in ('ordinary', 'generalization', 'all'):
        raise ValueError('invalid suite')
    if category is not None:
        if suite != 'generalization' or category not in 'ABCDE' or len(category) != 1:
            raise ValueError('category must be A-E for generalization')
        return [case for case in generalization() if case['category'] == category]
    if suite == 'ordinary':
        return ordinary_cases()
    if suite == 'generalization':
        return generalization()
    return ordinary_cases() + generalization()


INFERENCE_SEED_BASE = 42


@cache
def _inference_seeds(task):
    cases = select_cases(task, 'all')
    if task in ('A11', 'A12'):
        return {case['case_id']: case['inference_seed'] for case in cases}
    return {case['case_id']: INFERENCE_SEED_BASE + index for index, case in enumerate(cases)}


def inference_seed_for_case(task, case_id, protocol=None):
    """Return the seed at this case's position in the full published suite."""
    if task in ('A2', 'A26'):
        return next(c['inference_seed'] for c in select_cases(task, 'all', protocol=protocol)
                    if c['case_id'] == case_id)
    try:
        return _inference_seeds(task)[case_id]
    except KeyError as error:
        raise ValueError(f'{task} case {case_id} is outside the standard policy suite') from error


def select_shard(cases, shard):
    if shard is None:
        return cases
    index, count = shard
    if not 0 <= index < count <= len(cases):
        raise ValueError('expected 0 <= shard index < shard count <= number of cases')
    return cases[index::count]


def select_case_range(cases, case_range):
    if case_range is None:
        return cases
    first, last = case_range
    if not 1 <= first <= last <= len(cases):
        raise ValueError('case range must be inside the selected suite')
    return cases[first - 1:last]


def prepare(task, suite, policies, category=None, shard=None, case_range=None, protocol=None):
    selected = select_case_range(select_shard(select_cases(task, suite, category, protocol), shard), case_range)
    if not policies or len(set(policies)) != len(policies):
        raise ValueError('provide distinct policy names')
    rows = []
    for policy in policies:
        if any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', part) for part in policy.split('/')):
            raise ValueError('invalid policy path')
        rows.extend(f"{policy} {case['scene_seed']} {policy}/{case['case_id']}" for case in selected)
    names = [line.split()[2] for line in rows]
    if len(set(names)) != len(names):
        raise ValueError('duplicate output names')
    if len({name.replace('/', '_') for name in names}) != len(names):
        raise ValueError('output names collide after queue path flattening')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,choices=('A3','A7','A1','A9','A4','B1','C6','A11','A12','A30','A2','A26'))
    p.add_argument('--task-protocol')
    p.add_argument('--suite',required=True,choices=('ordinary','generalization','all'))
    p.add_argument('--category',choices=list('ABCDE'))
    p.add_argument('--policy',action='append',required=True,help='registered policy/checkpoint; repeat for each model')
    p.add_argument('--output',type=Path,required=True,help='new runs.txt path; existing files are not overwritten')
    args=p.parse_args()
    rows=prepare(args.task,args.suite,args.policy,args.category,protocol=args.task_protocol)
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write('\n'.join(rows)+'\n')
    print(f'{args.task}: wrote {len(rows)} runs to {args.output}')

if __name__ == '__main__':
    main()
