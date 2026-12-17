"""Regenerate the B1 case table from the runner with PYTHONPATH=src:evaluation/runners.
The inference seed is the case position in the full suite plus 42, including when run in a shard.
"""
import json
from pathlib import Path

import b1_generalization as g
from b1_gen_eval import PLAIN_SEEDS

DURATION_S = 60


def main():
    out = Path(__file__).resolve().parents[6]/'evaluation/task_suites/b1/cases_20261213.json'
    ordinary = [dict(case_id=f'normal_{k + 1:03d}', category='ordinary', kind='normal', variant={},
                     scene_seed=seed) for k, seed in enumerate(PLAIN_SEEDS)]
    counts, general = {}, []
    for k in range(g.PIPELINE_SIZE):
        seed = g.SUITE_FIRST + k
        case = g.suite_case(seed)
        counts[case['category']] = counts.get(case['category'], 0) + 1
        general.append(dict(case_id=f"{case['category']}{counts[case['category']]:03d}_{case['kind']}",
                            category=case['category'], kind=case['kind'], variant=case['params'], scene_seed=seed))
    doc = dict(task='B1', task_id='b1', duration_s=DURATION_S,
               source='evaluation/runners/b1_generalization.py (PIPELINE), evaluation/runners/b1_gen_eval.py (PLAIN_SEEDS)',
               tool='evaluation/runners/task_data/b1/tools/generalization/write_suite_cases.py',
               ordinary=ordinary, generalization=general)
    out.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(out, len(ordinary), len(general), counts)


if __name__ == '__main__':
    main()
