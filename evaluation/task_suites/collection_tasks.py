"""A2/A26 adapters to the shared fixed-suite queue. No simulator imports."""
from copy import deepcopy

DEFAULT_PROTOCOL = {'A2': 'unique350_v2', 'A26': 'switchonly_v3'}
PROTOCOLS = {'A2': ('e10_v1', 'unique350_v2'), 'A26': ('switchonly_v3',)}


def case_table(task, protocol=None):
    protocol = protocol or DEFAULT_PROTOCOL[task]
    if protocol not in PROTOCOLS[task]:
        raise ValueError(f'{task} protocol must be one of {PROTOCOLS[task]}')
    if task == 'A2':
        from evaluation.a2.protocol import cases
        rows = cases(protocol)
    else:
        from evaluation.a26.generalization_v3 import manifest
        rows = manifest()['cases']
    output = []
    for row in rows:
        row = deepcopy(row)
        row['case_id'] = row['id']
        row['protocol'] = protocol
        row['scene_seed'] = row.get('rollout_seed', row.get('seed', row['layout_seed']))
        row['inference_seed'] = row['policy_seed']*100000 if task == 'A2' else 1234 + row['seed']
        row['query_seed_rule'] = 'inference_seed + query_frame'
        output.append(row)
    return output


def selected_cases(task, suite, category=None, protocol=None):
    rows = case_table(task, protocol)
    if suite == 'smoke':
        if category:
            raise ValueError('Smoke selects every subkind; do not set --category')
        selected = {}
        for row in rows:
            selected.setdefault((row['category'], row['kind']), row)
        return list(selected.values())
    if suite not in ('all', 'ordinary', 'generalization'):
        raise ValueError('Unknown suite')
    if category is not None and (suite != 'generalization' or category not in tuple('ABCDE')):
        raise ValueError('Select category A-E with generalization')
    return [r for r in rows if
            (suite == 'all' or (r['category'] == 'plain') == (suite == 'ordinary'))
            and (category is None or r['category'] == category)]


def runner(task, protocol, budget):
    return (f'-m evaluation.task_suites.collection_rollout --task-id {task} '
            f'--protocol {protocol} --budget-s {budget} --case-id {{name}} '
            '--seed {seed} --policy {policy} --task-text {task} --output {output}')
